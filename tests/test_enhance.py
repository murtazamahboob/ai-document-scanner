import numpy as np

from docscan.enhance import (
    adaptive_binarize,
    contrast_stretch,
    illumination_correct,
    ink_precision,
    ink_recall,
    local_mean,
    sharpness,
)
from docscan.synthetic import make_page


def test_local_mean_constant():
    img = np.full((9, 9), 50.0)
    assert np.allclose(local_mean(img, 2), 50.0)


def test_illumination_correct_flattens_gradient():
    # A page under a linear light gradient: bright on the left, dark right.
    yy, xx = np.mgrid[0:100, 0:100].astype(float)
    gradient = 200.0 - 1.2 * xx
    page, _ = make_page()
    lit = np.clip(page[:100, :100] * (gradient / 200.0), 0, 255)
    corrected = illumination_correct(lit)
    # Background (non-ink) columns should be much flatter after correction.
    left = corrected[:, :20].mean()
    right = corrected[:, -20:].mean()
    assert abs(left - right) < abs(lit[:, :20].mean() - lit[:, -20:].mean())


def test_adaptive_binarize_recovers_text():
    page, mask = make_page(seed=1)
    binary = adaptive_binarize(page)
    assert ink_recall(binary, mask) > 0.97
    assert ink_precision(binary, mask) > 0.97


def test_adaptive_binarize_under_shadow():
    page, mask = make_page(seed=1)
    yy, xx = np.mgrid[0:600, 0:424].astype(float)
    shadow = 1.0 - 0.5 * np.clip(xx / 424.0, 0, 1)
    lit = page * shadow
    corrected = illumination_correct(lit)
    binary = adaptive_binarize(corrected)
    assert ink_recall(binary, mask) > 0.95


def test_contrast_stretch_spans_range():
    img = np.full((10, 10), 100.0)
    img[0, 0] = 50.0
    img[-1, -1] = 150.0
    out = contrast_stretch(img)
    assert out.min() == 0.0 and out.max() == 255.0


def test_sharpness_blur_is_lower():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, size=(60, 60))
    from docscan.detect import box_blur

    assert sharpness(box_blur(img, 3)) < sharpness(img)


def test_ink_recall_precision_perfect():
    truth = np.zeros((10, 10), dtype=bool)
    truth[2:5, 2:5] = True
    assert ink_recall(truth, truth) == 1.0
    assert ink_precision(truth, truth) == 1.0
    assert ink_recall(np.zeros((10, 10), dtype=bool), truth) == 0.0
