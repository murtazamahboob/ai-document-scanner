import json
import subprocess
import sys

import numpy as np
import pytest

from docscan.cli import main
from docscan.io_png import read_png_gray, write_png_gray
from docscan.pipeline import scan_document
from docscan.report import ascii_thumbnail, report_html
from docscan.synthetic import make_scene


def test_png_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(30, 40), dtype=np.uint8)
    path = tmp_path / "img.png"
    write_png_gray(img, str(path))
    back = read_png_gray(str(path))
    assert np.array_equal(back, img)


def test_png_rejects_non_png(tmp_path):
    path = tmp_path / "not.png"
    path.write_bytes(b"hello")
    with pytest.raises(ValueError):
        read_png_gray(str(path))


def test_cli_scan_writes_outputs(tmp_path):
    scene = make_scene("straight")
    src = tmp_path / "photo.png"
    write_png_gray(scene["photo"], str(src))
    out_dir = tmp_path / "out"
    rc = main(["scan", str(src), "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "photo.warped.png").exists()
    assert (out_dir / "photo.enhanced.png").exists()
    assert (out_dir / "photo.binary.png").exists()


def test_cli_demo_and_benchmark(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "5/5 scenes PASS" in out
    assert main(["benchmark"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["passed"] == 5


def test_cli_report(tmp_path):
    out = tmp_path / "report.html"
    assert main(["report", "--output", str(out)]) == 0
    html = out.read_text()
    for name in ("straight", "shadow", "dim"):
        assert name in html


def test_ascii_thumbnail_shape():
    binary = np.zeros((60, 48), dtype=bool)
    binary[10:20, 10:20] = True
    art = ascii_thumbnail(binary, width=48)
    lines = art.split("\n")
    assert len(lines) == 30
    assert any("#" in line or "@" in line for line in lines)


def test_report_html_has_table():
    scene = make_scene("rotated")
    result = scan_document(scene["photo"], name="rotated", truth_corners=scene["corners"], truth_text_mask=scene["text_mask"])
    html = report_html([result])
    assert "<table>" in html and "rotated" in html and "PASS" in html


def test_module_entry_point():
    proc = subprocess.run(
        [sys.executable, "-m", "docscan", "benchmark"],
        cwd=str(__file__.rsplit("/tests/", 1)[0]),
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["passed"] == 5
