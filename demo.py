"""Demo: scan the 5 synthetic scenes and save the results.

Run:  python demo.py
Writes outputs/summary.json, one warped/enhanced/binary PNG per scene,
and outputs/report.html.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from docscan.io_png import write_png_gray
from docscan.pipeline import batch_scan, summarise
from docscan.report import report_html
from docscan.synthetic import make_scene, scene_names


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = [make_scene(name) for name in scene_names()]
    results = batch_scan(scenes)
    for r in results:
        m = r.metrics
        print(
            f"{r.name:>9}: {r.verdict:6} corner err {m['corner_error_px']:5.1f}px  "
            f"ink recall {m['ink_recall']:.3f}  precision {m['ink_precision']:.3f}  "
            f"skew {m['skew_deg']:5.1f}deg  sharpness {m['sharpness_before']:.0f} -> {m['sharpness_after']:.0f}"
        )
        write_png_gray(r.warped, str(out_dir / f"{r.name}.warped.png"))
        write_png_gray(r.enhanced, str(out_dir / f"{r.name}.enhanced.png"))
        write_png_gray((~r.binary).astype("uint8") * 255, str(out_dir / f"{r.name}.binary.png"))
    summary = summarise(results)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "report.html").write_text(report_html(results), encoding="utf-8")
    print(f"\n{summary['passed']}/{summary['scenes']} scenes PASS; "
          f"worst corner error {summary['worst_corner_error_px']:.1f}px, "
          f"mean ink recall {summary['mean_ink_recall']:.3f}")
    print(f"outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
