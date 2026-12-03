"""End-to-end scan pipeline: detect -> warp -> enhance -> judge quality."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detect import detect_corners
from .enhance import (
    adaptive_binarize,
    contrast_stretch,
    illumination_correct,
    ink_fraction,
    ink_precision,
    ink_recall,
    sharpness,
)
from .geometry import compute_homography, quad_area, skew_angle, warp_perspective
from .synthetic import PAGE_H, PAGE_W

DEFAULT_W, DEFAULT_H = PAGE_W, PAGE_H


@dataclass
class ScanResult:
    name: str
    corners: np.ndarray
    found: bool
    warped: np.ndarray
    enhanced: np.ndarray
    binary: np.ndarray
    metrics: dict = field(default_factory=dict)
    verdict: str = "REVIEW"


def _dilate1(mask: np.ndarray) -> np.ndarray:
    """3x3 dilation (OR of a pixel with its 8 neighbours)."""
    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= np.roll(np.roll(m, dy, axis=0), dx, axis=1)
    out[0, :] = m[0, :]
    out[-1, :] = m[-1, :]
    out[:, 0] = m[:, 0]
    out[:, -1] = m[:, -1]
    return out


def scan_document(
    photo: np.ndarray,
    name: str = "scan",
    out_w: int = DEFAULT_W,
    out_h: int = DEFAULT_H,
    truth_corners: np.ndarray | None = None,
    truth_text_mask: np.ndarray | None = None,
) -> ScanResult:
    """Scan one photo and return the rectified, enhanced page plus metrics.

    With ``truth_corners`` / ``truth_text_mask`` (synthetic scenes only)
    the metrics also include corner error in pixels and ink recall /
    precision, so the pipeline can be scored exactly.
    """
    photo = np.asarray(photo, dtype=np.float64)
    if photo.ndim == 3:  # tolerate RGB input by averaging channels
        photo = photo.mean(axis=2)
    detection = detect_corners(photo)
    corners = detection["corners"]
    src = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float64)
    homography = compute_homography(corners, src)
    warped = warp_perspective(photo, homography, out_w, out_h, fill=255.0)
    enhanced = contrast_stretch(illumination_correct(warped))
    binary = adaptive_binarize(enhanced)

    photo_area = float(photo.shape[0] * photo.shape[1])
    metrics: dict = {
        "found": bool(detection["found"]),
        "quad_points": int(detection["quad_points"]),
        "threshold": float(detection["threshold"]),
        "quad_area_fraction": quad_area(corners) / photo_area,
        "skew_deg": skew_angle(corners),
        "sharpness_before": sharpness(warped),
        "sharpness_after": sharpness(enhanced),
        "contrast_after": float(np.percentile(enhanced, 99) - np.percentile(enhanced, 1)),
        "ink_fraction": ink_fraction(binary),
    }
    if truth_corners is not None:
        corner_error = float(np.max(np.hypot(*(corners - np.asarray(truth_corners)).T)))
        metrics["corner_error_px"] = corner_error
        metrics["mean_corner_error_px"] = float(np.mean(np.hypot(*(corners - np.asarray(truth_corners)).T)))
    if truth_text_mask is not None:
        # Both the rectified binary image and the ground-truth text mask
        # live in page coordinates (the output frame is page-sized), so
        # recall/precision compare them directly: detection error shows
        # up here as misalignment between ink and truth. Scored with a
        # 1 px boundary tolerance (both masks dilated by 1 px): the
        # warp's bilinear resampling softens ink edges by ~1 px, so
        # exact-pixel scoring would punish sub-pixel edge placement
        # rather than real readability loss.
        interior = np.zeros_like(binary)
        interior[5:-5, 5:-5] = True
        truth = np.asarray(truth_text_mask, dtype=bool)
        metrics["ink_recall"] = ink_recall(
            _dilate1(binary) & interior, truth & interior
        )
        metrics["ink_precision"] = ink_precision(
            binary & interior, _dilate1(truth) & interior
        )

    verdict = _verdict(metrics)
    return ScanResult(
        name=name,
        corners=corners,
        found=bool(detection["found"]),
        warped=warped,
        enhanced=enhanced,
        binary=binary,
        metrics=metrics,
        verdict=verdict,
    )


def _verdict(metrics: dict) -> str:
    """PASS when the page was found, fills a sane part of the frame, is not
    wildly skewed, and the enhanced page has real contrast and ink."""
    if not metrics.get("found"):
        return "REVIEW"
    if not (0.08 <= metrics["quad_area_fraction"] <= 0.98):
        return "REVIEW"
    if abs(metrics["skew_deg"]) > 35:
        return "REVIEW"
    if metrics["contrast_after"] < 40:
        return "REVIEW"
    if not (0.01 <= metrics["ink_fraction"] <= 0.45):
        return "REVIEW"
    if "ink_recall" in metrics and metrics["ink_recall"] < 0.85:
        return "REVIEW"
    return "PASS"


def batch_scan(scenes: list[dict]) -> list[ScanResult]:
    """Scan a list of scene dicts (as built by ``synthetic.make_scene``)."""
    results = []
    for scene in scenes:
        results.append(
            scan_document(
                scene["photo"],
                name=scene["name"],
                truth_corners=scene.get("corners"),
                truth_text_mask=scene.get("text_mask"),
            )
        )
    return results


def summarise(results: list[ScanResult]) -> dict:
    """Aggregate numbers for a batch: pass rate, worst corner error, mean recall."""
    if not results:
        return {"scenes": 0, "passed": 0, "pass_rate": 0.0}
    passed = sum(1 for r in results if r.verdict == "PASS")
    errors = [r.metrics["corner_error_px"] for r in results if "corner_error_px" in r.metrics]
    recalls = [r.metrics["ink_recall"] for r in results if "ink_recall" in r.metrics]
    return {
        "scenes": len(results),
        "passed": passed,
        "pass_rate": passed / len(results),
        "worst_corner_error_px": max(errors) if errors else None,
        "mean_corner_error_px": float(np.mean(errors)) if errors else None,
        "mean_ink_recall": float(np.mean(recalls)) if recalls else None,
        "min_ink_recall": min(recalls) if recalls else None,
    }
