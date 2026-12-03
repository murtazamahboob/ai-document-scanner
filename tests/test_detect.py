import numpy as np

from docscan.detect import approx_quad, box_blur, convex_hull, detect_corners, otsu_threshold
from docscan.synthetic import make_page, make_scene


def test_box_blur_constant_image():
    img = np.full((10, 12), 77.0)
    assert np.allclose(box_blur(img, 3), 77.0)


def test_box_blur_smooths_step():
    img = np.zeros((20, 20))
    img[:, 10:] = 200.0
    blurred = box_blur(img, 2)
    assert blurred[10, 9] > 0 and blurred[10, 9] < 200
    assert blurred[10, 0] == 0 and blurred[10, 19] == 200


def test_otsu_separates_bimodal():
    img = np.zeros((20, 20))
    img[:10] = 40.0
    img[10:] = 220.0
    t = otsu_threshold(img)
    assert 40 <= t < 220


def test_convex_hull_square():
    pts = np.array([[0, 0], [5, 0], [10, 0], [10, 10], [0, 10], [5, 5]], dtype=float)
    hull = convex_hull(pts)
    assert len(hull) == 4
    assert {(int(x), int(y)) for x, y in hull} == {(0, 0), (10, 0), (10, 10), (0, 10)}


def test_approx_quad_rectangle():
    hull = np.array([[0, 0], [3, 0], [7, 0], [10, 0], [10, 5], [10, 10], [5, 10], [0, 10]], dtype=float)
    quad = approx_quad(hull, epsilon=2.0)
    assert len(quad) == 4


def _corner_error(name, tol):
    scene = make_scene(name)
    result = detect_corners(scene["photo"])
    assert result["found"] is True
    assert result["quad_points"] == 4
    err = float(np.max(np.hypot(*(result["corners"] - scene["corners"]).T)))
    assert err <= tol, f"{name}: corner error {err:.1f}px > {tol}px"


def test_detect_straight():
    _corner_error("straight", 3.0)


def test_detect_rotated():
    _corner_error("rotated", 4.0)


def test_detect_tilted():
    _corner_error("tilted", 5.0)


def test_detect_shadow():
    _corner_error("shadow", 4.0)


def test_detect_dim():
    _corner_error("dim", 5.0)


def test_detect_blank_photo_not_found():
    photo = np.full((100, 120), 40.0)
    result = detect_corners(photo)
    assert result["found"] is False


def test_make_page_has_ink():
    page, mask = make_page(seed=3)
    assert page.shape == (600, 424)
    assert 0.05 < mask.mean() < 0.30
    assert page[mask].mean() < 100  # ink is dark
    assert page[~mask].mean() > 200  # paper is bright
