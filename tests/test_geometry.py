import numpy as np
import pytest

from docscan.geometry import (
    apply_homography,
    compute_homography,
    order_points,
    quad_area,
    skew_angle,
    warp_perspective,
)


def test_order_points_unsorted():
    pts = np.array([[10, 0], [0, 10], [0, 0], [10, 10]], dtype=float)
    ordered = order_points(pts)
    assert np.allclose(ordered[0], [0, 0])
    assert np.allclose(ordered[1], [10, 0])
    assert np.allclose(ordered[2], [10, 10])
    assert np.allclose(ordered[3], [0, 10])


def test_homography_identity():
    src = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    h = compute_homography(src, src)
    assert np.allclose(h, np.eye(3), atol=1e-9)


def test_homography_round_trip():
    src = np.array([[0, 0], [100, 0], [100, 80], [0, 80]], dtype=float)
    dst = np.array([[10, 20], [90, 15], [95, 75], [5, 70]], dtype=float)
    h = compute_homography(src, dst)
    assert np.allclose(apply_homography(src, h), dst, atol=1e-6)
    h_back = compute_homography(dst, src)
    assert np.allclose(apply_homography(dst, h_back), src, atol=1e-6)


def test_homography_degenerate_raises():
    src = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float)
    with pytest.raises(ValueError):
        compute_homography(src, src)


def test_warp_identity():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, size=(40, 50))
    out = warp_perspective(img, np.eye(3), 50, 40)
    assert np.allclose(out, img, atol=1e-6)


def test_warp_shifts_content():
    img = np.zeros((20, 20))
    img[5, 5] = 255.0
    # Translate the source by (+3, +2) in the output frame.
    src = np.array([[0, 0], [19, 0], [19, 19], [0, 19]], dtype=float)
    dst = src + np.array([3, 2])
    h = compute_homography(src, dst)
    out = warp_perspective(img, h, 20, 20, fill=0.0)
    assert out[7, 8] > 200  # the bright pixel moved to (y=7, x=8)
    assert out[5, 5] < 1


def test_quad_area_unit_square():
    pts = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    assert quad_area(pts) == pytest.approx(100.0)


def test_skew_angle_flat_and_tilted():
    flat = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], dtype=float)
    assert skew_angle(flat) == pytest.approx(0.0, abs=1e-9)
    tilted = np.array([[0, 0], [100, 20], [100, 70], [0, 50]], dtype=float)
    assert skew_angle(tilted) == pytest.approx(np.degrees(np.arctan2(20, 100)), abs=1e-9)
