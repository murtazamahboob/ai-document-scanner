"""Geometry helpers: corner ordering, homographies and perspective warps.

Everything here is pure NumPy. Points are ``(x, y)`` pairs with ``x`` the
column and ``y`` the row, matching image-array indexing ``img[y, x]``.
"""

from __future__ import annotations

import numpy as np


def order_points(points: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    Uses the classic sum/difference trick: the top-left point has the
    smallest ``x + y``, the bottom-right the largest, the top-right the
    smallest ``y - x`` and the bottom-left the largest.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float64)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right
    ordered[1] = pts[np.argmin(d)]  # top-right
    ordered[3] = pts[np.argmax(d)]  # bottom-left
    return ordered


def compute_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return the 3x3 homography mapping ``src`` points onto ``dst`` points.

    Solves the 8-unknown DLT system with ``h33 = 1``. Raises
    ``ValueError`` for degenerate (e.g. collinear) inputs.
    """
    src = np.asarray(src, dtype=np.float64).reshape(4, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(4, 2)
    a = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i, ((x, y), (xp, yp)) in enumerate(zip(src, dst)):
        a[2 * i] = [-x, -y, -1, 0, 0, 0, x * xp, y * xp]
        a[2 * i + 1] = [0, 0, 0, -x, -y, -1, x * yp, y * yp]
        b[2 * i] = -xp
        b[2 * i + 1] = -yp
    try:
        h = np.linalg.solve(a, b)
    except np.linalg.LinAlgError as exc:  # singular: fall back to least squares
        h, *_ = np.linalg.lstsq(a, b, rcond=None)
        if np.linalg.matrix_rank(a) < 8:
            raise ValueError("degenerate point set: cannot fit a homography") from exc
    return np.append(h, 1.0).reshape(3, 3)


def apply_homography(points: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Map ``(n, 2)`` points through homography ``h``."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homog = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    mapped = homog @ np.asarray(h, dtype=np.float64).T
    return mapped[:, :2] / mapped[:, 2:3]


def warp_perspective(
    image: np.ndarray, h: np.ndarray, out_w: int, out_h: int, fill: float = 255.0
) -> np.ndarray:
    """Warp ``image`` through homography ``h`` into an ``(out_h, out_w)`` frame.

    ``h`` maps source coordinates to destination coordinates; the warp is
    computed by inverse-mapping each output pixel and bilinearly sampling
    the source. Pixels mapping outside the source are filled with ``fill``.
    """
    img = np.asarray(image, dtype=np.float64)
    ys, xs = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    h_inv = np.linalg.inv(np.asarray(h, dtype=np.float64))
    denom = h_inv[2, 0] * xs + h_inv[2, 1] * ys + h_inv[2, 2]
    src_x = (h_inv[0, 0] * xs + h_inv[0, 1] * ys + h_inv[0, 2]) / denom
    src_y = (h_inv[1, 0] * xs + h_inv[1, 1] * ys + h_inv[1, 2]) / denom

    h_src, w_src = img.shape[:2]
    valid = (src_x >= 0) & (src_x <= w_src - 1) & (src_y >= 0) & (src_y <= h_src - 1)
    x0 = np.clip(np.floor(src_x).astype(int), 0, w_src - 1)
    y0 = np.clip(np.floor(src_y).astype(int), 0, h_src - 1)
    x1 = np.clip(x0 + 1, 0, w_src - 1)
    y1 = np.clip(y0 + 1, 0, h_src - 1)
    dx = np.clip(src_x - x0, 0.0, 1.0)
    dy = np.clip(src_y - y0, 0.0, 1.0)

    if img.ndim == 2:
        top = img[y0, x0] * (1 - dx) + img[y0, x1] * dx
        bottom = img[y1, x0] * (1 - dx) + img[y1, x1] * dx
        out = top * (1 - dy) + bottom * dy
    else:  # pragma: no cover - grayscale pipeline only, kept for completeness
        top = img[y0, x0] * (1 - dx)[..., None] + img[y0, x1] * dx[..., None]
        bottom = img[y1, x0] * (1 - dx)[..., None] + img[y1, x1] * dx[..., None]
        out = top * (1 - dy)[..., None] + bottom * dy[..., None]
    return np.where(valid, out, fill)


def quad_area(points: np.ndarray) -> float:
    """Shoelace area of a quadrilateral (absolute value)."""
    pts = order_points(points)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def skew_angle(points: np.ndarray) -> float:
    """Angle in degrees of the quad's top edge relative to horizontal."""
    pts = order_points(points)
    top = pts[1] - pts[0]
    return float(np.degrees(np.arctan2(top[1], top[0])))
