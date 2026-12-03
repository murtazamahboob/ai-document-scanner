import numpy as np

from docscan.pipeline import batch_scan, scan_document, summarise
from docscan.synthetic import make_scene, scene_names


def _scene(name):
    s = make_scene(name)
    return scan_document(s["photo"], name=name, truth_corners=s["corners"], truth_text_mask=s["text_mask"])


def test_scan_straight_passes():
    r = _scene("straight")
    assert r.verdict == "PASS"
    assert r.metrics["corner_error_px"] <= 3.0
    assert r.metrics["ink_recall"] > 0.95
    assert r.warped.shape == (600, 424)


def test_all_scenes_pass():
    for name in scene_names():
        r = _scene(name)
        assert r.verdict == "PASS", f"{name}: {r.metrics}"
        assert r.metrics["corner_error_px"] <= 5.0
        assert r.metrics["ink_recall"] > 0.90
        assert r.metrics["ink_precision"] > 0.90


def test_scan_dim_scene_still_passes():
    r = _scene("dim")
    assert r.verdict == "PASS"
    assert r.metrics["ink_recall"] > 0.90


def test_batch_and_summary():
    scenes = [make_scene(n) for n in scene_names()]


    results = batch_scan(scenes)
    summary = summarise(results)
    assert summary["scenes"] == 5
    assert summary["passed"] == 5
    assert summary["pass_rate"] == 1.0
    assert summary["worst_corner_error_px"] <= 5.0
    assert summary["mean_ink_recall"] > 0.90


def test_scan_blank_photo_is_review():
    photo = np.full((300, 300), 40.0)
    r = scan_document(photo, name="blank")
    assert r.verdict == "REVIEW"
    assert r.found is False


def test_scan_rgb_input_tolerated():
    scene = make_scene("straight")
    rgb = np.stack([scene["photo"]] * 3, axis=2)
    r = scan_document(rgb, name="rgb", truth_corners=scene["corners"], truth_text_mask=scene["text_mask"])
    assert r.verdict == "PASS"


def test_scan_deterministic():
    scene = make_scene("tilted")
    a = scan_document(scene["photo"], truth_corners=scene["corners"], truth_text_mask=scene["text_mask"])
    b = scan_document(scene["photo"], truth_corners=scene["corners"], truth_text_mask=scene["text_mask"])
    assert np.allclose(a.corners, b.corners)
    assert a.metrics["ink_recall"] == b.metrics["ink_recall"]


def test_summarise_empty():
    assert summarise([]) == {"scenes": 0, "passed": 0, "pass_rate": 0.0}
