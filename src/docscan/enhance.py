"""Enhancement: de-shadow, binarise and score a warped page.

A scanned page photographed under uneven light is fixed in two steps:
illumination correction (divide by a heavily blurred background estimate,
which removes shadows and vignetting while keeping the ink) and adaptive
binarisation (each pixel is ink when it is clearly darker than its local
neighbourhood). Both use integral images, so they run in linear time.
"""

from __future__ import annotations

import numpy as np

from .detect import box_blur


def _integral(image: np.ndarray) -> np.ndarray:
    integral = np.zeros((image.shape[0] + 1, image.shape[1] + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(image, axis=0), axis=1)
    return integral


def local_mean(image: np.ndarray, radius: int) -> np.ndarray:
    """Mean of a ``(2r+1) x (2r+1)`` window around every pixel (edge-padded)."""
    img = np.asarray(image, dtype=np.float64)
    if radius <= 0:
        return img.copy()
    padded = np.pad(img, radius, mode="edge")
    integral = _integral(padded)
    h, w = img.shape
    k = 2 * radius + 1
    return (
        integral[k : k + h, k : k + w]
        - integral[k : k + h, :w]
        - integral[:h, k : k + w]
        + integral[:h, :w]
    ) / (k * k)


def illumination_correct(image: np.ndarray) -> np.ndarray:
    """Remove a slow light gradient: divide by a large-scale blur.

    The background estimate is a box blur with radius ~1/10 of the shorter
    side. Ink is high-frequency, so it survives the division; shadows and
    vignetting do not. Output is rescaled to the input's mean brightness.
    """
    img = np.asarray(image, dtype=np.float64)
    radius = max(12, min(img.shape) // 10)
    background = box_blur(img, radius)
    background = np.maximum(background, 1.0)
    corrected = img / background * float(np.mean(background))
    return np.clip(corrected, 0, 255)


def adaptive_binarize(image: np.ndarray, radius: int = 15, offset: float = 18.0) -> np.ndarray:
    """Ink mask: pixel is ink when darker than its local mean minus ``offset``."""
    img = np.asarray(image, dtype=np.float64)
    mean = local_mean(img, radius)
    return img < (mean - offset)


def contrast_stretch(image: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    """Linear stretch of the ``low``..``high`` percentile range to 0..255."""
    img = np.asarray(image, dtype=np.float64)
    lo, hi = np.percentile(img, [low, high])
    if hi <= lo:
        return np.clip(img, 0, 255)
    return np.clip((img - lo) * 255.0 / (hi - lo), 0, 255)


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian -- a focus/blur score (higher = sharper)."""
    img = np.asarray(image, dtype=np.float64)
    lap = (
        -4.0 * img
        + np.roll(img, 1, axis=0)
        + np.roll(img, -1, axis=0)
        + np.roll(img, 1, axis=1)
        + np.roll(img, -1, axis=1)
    )
    lap = lap[1:-1, 1:-1]  # drop the wrap-around border rows/columns
    return float(np.var(lap))


def ink_fraction(binary: np.ndarray) -> float:
    """Fraction of pixels classified as ink."""
    return float(np.mean(np.asarray(binary, dtype=bool)))


def ink_recall(binary: np.ndarray, truth_mask: np.ndarray) -> float:
    """Fraction of true ink pixels recovered by ``binary`` (needs ground truth)."""
    truth = np.asarray(truth_mask, dtype=bool)
    if truth.sum() == 0:
        return 1.0
    return float(np.mean(np.asarray(binary, dtype=bool)[truth]))


def ink_precision(binary: np.ndarray, truth_mask: np.ndarray) -> float:
    """Fraction of predicted ink pixels that are truly ink (needs ground truth)."""
    pred = np.asarray(binary, dtype=bool)
    truth = np.asarray(truth_mask, dtype=bool)
    if pred.sum() == 0:
        return 0.0
    return float(np.mean(truth[pred]))
