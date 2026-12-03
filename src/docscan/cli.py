"""Command-line interface: ``docscan scan|demo|benchmark|report``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .io_png import read_png_gray, write_png_gray
from .pipeline import batch_scan, scan_document, summarise
from .report import report_html
from .synthetic import make_scene, scene_names


def _metrics_json(result) -> dict:
    metrics = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.metrics.items()}
    return {"name": result.name, "verdict": result.verdict, "metrics": metrics}


def cmd_scan(args: argparse.Namespace) -> int:
    photo = read_png_gray(args.input).astype(np.float64)
    result = scan_document(photo, name=Path(args.input).stem, out_w=args.width, out_h=args.height)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem
    write_png_gray(result.warped, str(out_dir / f"{stem}.warped.png"))
    write_png_gray(result.enhanced, str(out_dir / f"{stem}.enhanced.png"))
    write_png_gray((~result.binary).astype(np.uint8) * 255, str(out_dir / f"{stem}.binary.png"))
    print(json.dumps(_metrics_json(result), indent=2))
    return 0 if result.verdict == "PASS" else 1


def cmd_demo(_args: argparse.Namespace) -> int:
    scenes = [make_scene(name) for name in scene_names()]
    results = batch_scan(scenes)
    for r in results:
        m = r.metrics
        print(
            f"{r.name:>9}: {r.verdict:6} corner err {m['corner_error_px']:5.1f}px  "
            f"ink recall {m['ink_recall']:.3f}  precision {m['ink_precision']:.3f}  "
            f"skew {m['skew_deg']:5.1f}deg  sharpness {m['sharpness_before']:.0f} -> {m['sharpness_after']:.0f}"
        )
    print(f"\n{summarise(results)['passed']}/{len(results)} scenes PASS")
    return 0


def cmd_benchmark(_args: argparse.Namespace) -> int:
    print(json.dumps(summarise(batch_scan([make_scene(n) for n in scene_names()])), indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    scenes = [make_scene(name) for name in scene_names()]
    results = batch_scan(scenes)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_html(results), encoding="utf-8")
    print(f"wrote {out} ({summarise(results)['passed']}/{len(results)} PASS)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docscan", description="Offline AI document scanner.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_scan = sub.add_parser("scan", help="scan one PNG photo")
    p_scan.add_argument("input", help="input grayscale PNG photo")
    p_scan.add_argument("--out-dir", default="outputs", help="where to write warped/enhanced/binary PNGs")
    p_scan.add_argument("--width", type=int, default=424)
    p_scan.add_argument("--height", type=int, default=600)
    p_scan.set_defaults(func=cmd_scan)
    p_demo = sub.add_parser("demo", help="run the 5-scene demo")
    p_demo.set_defaults(func=cmd_demo)
    p_bench = sub.add_parser("benchmark", help="print the batch summary as JSON")
    p_bench.set_defaults(func=cmd_benchmark)
    p_rep = sub.add_parser("report", help="write an HTML batch report")
    p_rep.add_argument("--output", default="outputs/report.html")
    p_rep.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
