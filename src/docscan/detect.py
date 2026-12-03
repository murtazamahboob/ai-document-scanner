"""Document detection: find the page quadrilateral in a photo.

Pipeline: light blur -> Otsu threshold (bright paper vs dark desk) ->
largest bright connected component (flood fill from the brightest pixel)
-> convex hull of its boundary -> Ramer-Douglas-Peucker simplification to
four corners, with a corner-centroid refinement. No OpenCV, no model.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .geometry import order_points


def box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    """Mean filter via an integral image (radius in pixels, >= 0)."""
    img = np.asarray(image, dtype=np.float64)
    if radius <= 0:
        return img.copy()
    padded = np.pad(img, radius, mode="edge")
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    h, w = img.shape
    k = 2 * radius + 1
    top_left = integral[:h, :w]
    top_right = integral[:h, k : k + w]
    bottom_left = integral[k : k + h, :w]
    bottom_right = integral[k : k + h, k : k + w]
    return (bottom_right - top_right - bottom_left + top_left) / (k * k)


def otsu_threshold(image: np.ndarray) -> float:
    """Otsu's threshold for a grayscale image (0..255)."""
    img = np.clip(np.rint(np.asarray(image, dtype=np.float64)), 0, 255).astype(np.uint8)
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    total = img.size
    sum_total = float(np.dot(hist, np.arange(256)))
    sum_bg = 0.0
    weight_bg = 0.0
    best_var, best_t = -1.0, 127.0
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var, best_t = var_between, float(t)
    return best_t


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Largest 4-connected component of a boolean mask (flood fill).

    Seeds from the brightest expected paper pixel: the mask pixel with
    the largest row+column distance from the border is not needed -- the
    paper is the dominant bright region, so we seed at the mask pixel
    closest to the image centre that is set, then flood-fill.
    """
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return mask.copy()
    centre = np.array([h / 2.0, w / 2.0])
    dist = (ys - centre[0]) ** 2 + (xs - centre[1]) ** 2
    seed = (int(ys[np.argmin(dist)]), int(xs[np.argmin(dist)]))
    seen = np.zeros_like(mask)
    queue: deque[tuple[int, int]] = deque([seed])
    seen[seed] = True
    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                queue.append((ny, nx))
    # If the seed landed in a small bright speck, the component is tiny;
    # fall back to the whole mask (the caller validates the quad anyway).
    if seen.sum() < 0.02 * mask.size:
        return mask
    return seen


def _boundary_points(component: np.ndarray) -> np.ndarray:
    """``(x, y)`` points on the boundary of a boolean component."""
    eroded = (
        np.roll(component, 1, axis=0)
        & np.roll(component, -1, axis=0)
        & np.roll(component, 1, axis=1)
        & np.roll(component, -1, axis=1)
    )
    boundary = component & ~eroded
    ys, xs = np.nonzero(boundary)
    return np.column_stack([xs, ys]).astype(np.float64)


def _outer_boundary(component: np.ndarray, hull: np.ndarray) -> np.ndarray:
    """Boundary points lying on the hull (the page's outer edge).

    The raw boundary also contains the edges of dark text bars inside
    the page (holes in the bright mask); those must not feed corner
    refinement. A point counts as outer when it lies within 2.5 px of
    a hull edge.
    """
    boundary = _boundary_points(component)
    if len(boundary) == 0 or len(hull) < 3:
        return boundary
    starts = hull
    ends = np.roll(hull, -1, axis=0)
    edge = ends - starts
    edge_len2 = np.sum(edge**2, axis=1)
    # Distance from every boundary point to every hull segment.
    rel = boundary[:, None, :] - starts[None, :, :]
    t = np.clip(np.sum(rel * edge[None, :, :], axis=2) / np.maximum(edge_len2, 1e-12), 0.0, 1.0)
    closest = starts[None, :, :] + t[:, :, None] * edge[None, :, :]
    dist = np.hypot(*(boundary[:, None, :] - closest).transpose(2, 0, 1))
    keep = dist.min(axis=1) < 2.5
    return boundary[keep]


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Monotone-chain convex hull of ``(n, 2)`` points, CCW, no duplicate last point."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points, dtype=np.float64)})
    if len(pts) <= 1:
        return np.array(pts, dtype=np.float64)
    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and _cross(np.array(lower[-2]), np.array(lower[-1]), np.array(p)) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(np.array(upper[-2]), np.array(upper[-1]), np.array(p)) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return np.array(hull, dtype=np.float64)


def _rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification of an open polyline."""
    if len(points) <= 2:
        return points
    start, end = points[0], points[-1]
    line = end - start
    length = float(np.hypot(*line))
    if length == 0:
        dists = np.hypot(*(points - start).T)
    else:
        # 2-D cross product (NumPy 2.x refuses np.cross on 2-D vectors).
        rel = start - points
        dists = np.abs(line[0] * rel[:, 1] - line[1] * rel[:, 0]) / length
    idx = int(np.argmax(dists))
    if dists[idx] > epsilon:
        left = _rdp(points[: idx + 1], epsilon)
        right = _rdp(points[idx:], epsilon)
        return np.vstack([left[:-1], right])
    return np.array([start, end])


def approx_quad(hull: np.ndarray, epsilon: float = 3.0) -> np.ndarray:
    """Simplify a closed hull to a quadrilateral (or fewer points).

    Tries increasing tolerances until exactly four points remain; the
    boundary of a photographed page is slightly wavy (bilinear warp +
    sensor noise), so a fixed tolerance either keeps spurious vertices
    near the corners or clips them. Falls back to the hull's extreme
    points (min/max sum and difference), which always yields four.
    """
    if len(hull) < 4:
        return hull
    closed = np.vstack([hull, hull[0]])
    best = None
    for eps in (epsilon, 5.0, 8.0, 12.0, 18.0, 25.0):
        simplified = _rdp(closed, eps)
        if len(simplified) > 1 and np.array_equal(simplified[0], simplified[-1]):
            simplified = simplified[:-1]
        if len(simplified) == 4:
            return simplified
        if best is None or len(simplified) < len(best):
            best = simplified
    if best is not None and len(best) == 4:
        return best
    # Extreme-point fallback: the four corners of a convex quad are the
    # points minimising/maximising x+y and y-x.
    extremes = order_points(
        np.array(
            [
                hull[np.argmin(hull.sum(axis=1))],
                hull[np.argmax(hull.sum(axis=1))],
                hull[np.argmin(hull[:, 1] - hull[:, 0])],
                hull[np.argmax(hull[:, 1] - hull[:, 0])],
            ]
        )
    )
    return extremes


def refine_corners(corners: np.ndarray, hull: np.ndarray, radius: float = 40.0) -> np.ndarray:
    """Refine quad corners by intersecting fitted edge lines.

    The blur used before thresholding chamfers sharp corners, so the
    RDP vertex can sit several pixels inside the true corner. Instead
    of trusting points at the corner, hull points 8..40 px away along
    each edge are fitted with a total-least-squares line per side; the
    refined corner is the intersection of the two lines. Falls back to
    the unrefined corner when a side has too few points or the lines
    are near-parallel.
    """
    ordered = order_points(corners)
    refined = []
    for i in range(4):
        corner = ordered[i]
        prev_c = ordered[i - 1]
        next_c = ordered[(i + 1) % 4]
        dists = np.hypot(*(hull - corner).T)
        near = hull[(dists >= 8.0) & (dists <= radius)]
        if len(near) < 8:
            refined.append(corner)
            continue
        d_prev = prev_c - corner
        d_next = next_c - corner
        d_prev = d_prev / (np.hypot(*d_prev) + 1e-12)
        d_next = d_next / (np.hypot(*d_next) + 1e-12)

        def line_distance(points: np.ndarray, direction: np.ndarray) -> np.ndarray:
            rel = points - corner
            along = rel @ direction
            perp = rel - np.outer(along, direction)
            return np.hypot(*(perp).T)

        side_prev = near[line_distance(near, d_prev) < line_distance(near, d_next)]
        side_next = near[line_distance(near, d_next) <= line_distance(near, d_prev)]
        if len(side_prev) < 4 or len(side_next) < 4:
            refined.append(corner)
            continue

        def fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            centre = points.mean(axis=0)
            _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
            return centre, vt[0]

        try:
            c1, v1 = fit_line(side_prev)
            c2, v2 = fit_line(side_next)
            a = np.column_stack([v1, -v2])
            if abs(np.linalg.det(a)) < 1e-6:
                refined.append(corner)
                continue
            t = np.linalg.solve(a, c2 - c1)
            point = c1 + t[0] * v1
            # Sanity: the refined corner must stay close to the original.
            refined.append(point if np.hypot(*(point - corner)) <= 25.0 else corner)
        except np.linalg.LinAlgError:
            refined.append(corner)
    return order_points(np.array(refined))


def detect_corners(photo: np.ndarray) -> dict:
    """Detect the page quadrilateral in a grayscale photo.

    Returns a dict with ``corners`` (ordered tl, tr, br, bl), ``mask``
    (the paper component), ``threshold`` (Otsu value) and ``quad_points``
    (how many points the simplification produced). If no quad is found,
    ``corners`` falls back to the image frame and ``found`` is False.
    """
    img = np.asarray(photo, dtype=np.float64)
    blurred = box_blur(img, 3)
    threshold = otsu_threshold(blurred)
    mask = blurred > threshold
    # Paper must be the bright class; if the bright class is almost the
    # whole frame the photo has no dark desk to separate from.
    component = _largest_component(mask)
    boundary = _boundary_points(component)
    corners = None
    quad_points = 0
    if len(boundary) >= 4:
        hull = convex_hull(boundary)
        simplified = approx_quad(hull, epsilon=3.0)
        quad_points = len(simplified)
        if len(simplified) == 4:
            # Refine against the dense outer boundary (the hull is too
            # sparse for line fitting: a straight edge contributes only
            # its ends).
            corners = refine_corners(order_points(simplified), _outer_boundary(component, hull))
    h, w = img.shape
    found = corners is not None
    if not found:
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    return {
        "corners": np.asarray(corners, dtype=np.float64),
        "mask": component,
        "threshold": threshold,
        "quad_points": quad_points,
        "found": bool(found),
    }
