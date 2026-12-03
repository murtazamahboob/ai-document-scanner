"""Synthetic document photos: no real documents, no camera needed.

A page is a white sheet with dark text bars, a heading and a ruled table,
drawn deterministically from a seed. A scene places that page on a dark,
textured background through a perspective warp, then adds a light gradient
(a shadow), vignetting and sensor noise. Every scene ships its ground-truth
corners and text mask, so detection and readability can be scored exactly.
"""

from __future__ import annotations

import numpy as np

from .geometry import apply_homography, compute_homography, warp_perspective

PAGE_W, PAGE_H = 424, 600


def make_page(width: int = PAGE_W, height: int = PAGE_H, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(page, text_mask)``: a synthetic printed page.

    ``page`` is float64 grayscale 0..255; ``text_mask`` is True exactly
    where ink (text bars, heading, table rules) was drawn.
    """
    rng = np.random.default_rng(seed)
    page = np.full((height, width), 245.0)
    mask = np.zeros((height, width), dtype=bool)
    # Heading bar.
    page[38:58, 36 : width - 36] = 32.0
    mask[38:58, 36 : width - 36] = True
    # Thin rule under the heading.
    page[66:69, 36 : width - 36] = 90.0
    mask[66:69, 36 : width - 36] = True
    # Body text: rows of dark bars with ragged right edges.
    y = 88
    while y + 7 < height - 90:
        line_w = int(rng.integers(int(width * 0.55), width - 72))
        page[y : y + 7, 36 : 36 + line_w] = 38.0
        mask[y : y + 7, 36 : 36 + line_w] = True
        y += 22
    # Ruled table near the foot of the page.
    top = height - 78
    page[top : top + 2, 36 : width - 36] = 70.0
    mask[top : top + 2, 36 : width - 36] = True
    for row in range(3):
        yy = top + 2 + row * 18
        page[yy : yy + 16, 36 : width - 36] = 250.0
        page[yy + 15 : yy + 16, 36 : width - 36] = 70.0
        mask[yy + 15 : yy + 16, 36 : width - 36] = True
    for col in (36, width // 2, width - 36):
        page[top:height - 12, col : col + 2] = 70.0
        mask[top:height - 12, col : col + 2] = True
    return page, mask


def _background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Dark desk surface: smooth gradient plus fine grain."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = 52.0 + 18.0 * (xx / max(w - 1, 1)) + 10.0 * (yy / max(h - 1, 1))
    grain = rng.normal(0.0, 4.0, size=(h, w))
    return np.clip(base + grain, 0, 255)


def place_scene(
    page: np.ndarray,
    corners: np.ndarray,
    bg_size: tuple[int, int] = (760, 560),
    seed: int = 0,
    shadow_strength: float = 0.0,
    shadow_angle_deg: float = 35.0,
    brightness: float = 1.0,
    noise: float = 3.0,
) -> np.ndarray:
    """Warp ``page`` onto a dark background at ``corners`` (tl, tr, br, bl).

    ``shadow_strength`` darkens one side of the photo along a diagonal
    gradient (0 = none, 0.45 = a heavy shadow across the page).
    ``brightness`` scales the whole photo; ``noise`` is Gaussian sigma.
    """
    rng = np.random.default_rng(seed)
    bg_h, bg_w = bg_size
    bg = _background(bg_h, bg_w, rng)
    h_page, w_page = page.shape
    src = np.array([[0, 0], [w_page - 1, 0], [w_page - 1, h_page - 1], [0, h_page - 1]], dtype=np.float64)
    h = compute_homography(src, np.asarray(corners, dtype=np.float64))
    warped = warp_perspective(page, h, bg_w, bg_h, fill=np.nan)
    # Where the page lands, replace the background; keep NaN as background.
    photo = np.where(np.isnan(warped), bg, warped)
    if shadow_strength > 0:
        theta = np.radians(shadow_angle_deg)
        yy, xx = np.mgrid[0:bg_h, 0:bg_w].astype(np.float64)
        along = (xx * np.cos(theta) + yy * np.sin(theta)) / (bg_w + bg_h)
        factor = 1.0 - shadow_strength * np.clip(along, 0.0, 1.0)
        photo = photo * factor
    photo = photo * brightness
    if noise > 0:
        photo = photo + rng.normal(0.0, noise, size=photo.shape)
    return np.clip(photo, 0, 255)


def make_scene(name: str, seed: int = 7) -> dict:
    """Build one named demo scene with its ground truth.

    Scenes: ``straight``, ``rotated`` (12 deg), ``tilted`` (perspective),
    ``shadow`` (heavy diagonal shadow), ``dim`` (low light + noise).
    Returns a dict with ``photo``, ``corners``, ``page`` and ``text_mask``.
    """
    page, text_mask = make_page(seed=seed)
    specs = {
        "straight": dict(
            corners=[[70, 60], [494, 60], [494, 660], [70, 660]], shadow=0.0, brightness=1.0, noise=3.0
        ),
        "rotated": dict(
            corners=[[120, 40], [520, 130], [450, 700], [50, 610]], shadow=0.0, brightness=1.0, noise=3.0
        ),
        "tilted": dict(
            corners=[[150, 90], [470, 50], [520, 640], [90, 700]], shadow=0.10, brightness=1.0, noise=3.0
        ),
        "shadow": dict(
            corners=[[90, 70], [500, 80], [480, 670], [80, 650]], shadow=0.45, brightness=1.0, noise=3.0
        ),
        "dim": dict(
            corners=[[100, 55], [490, 75], [470, 665], [85, 645]], shadow=0.15, brightness=0.55, noise=7.0
        ),
    }
    if name not in specs:
        raise ValueError(f"unknown scene {name!r}; choose from {sorted(specs)}")
    spec = specs[name]
    photo = place_scene(
        page,
        np.array(spec["corners"], dtype=np.float64),
        seed=seed,
        shadow_strength=spec["shadow"],
        brightness=spec["brightness"],
        noise=spec["noise"],
    )
    return {
        "name": name,
        "photo": photo,
        "corners": np.array(spec["corners"], dtype=np.float64),
        "page": page,
        "text_mask": text_mask,
    }


def warp_mask(mask: np.ndarray, corners: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Warp a boolean mask through the page->photo homography (nearest)."""
    h, w = mask.shape
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    hom = compute_homography(src, np.asarray(corners, dtype=np.float64))
    warped = warp_perspective(mask.astype(np.float64), hom, out_w, out_h, fill=0.0)
    return warped > 0.5


def scene_names() -> list[str]:
    return ["straight", "rotated", "tilted", "shadow", "dim"]
