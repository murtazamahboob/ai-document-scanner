"""Minimal usage example: scan one synthetic scene and print its verdict."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docscan.pipeline import scan_document
from docscan.synthetic import make_scene

scene = make_scene("shadow")
result = scan_document(scene["photo"], name="shadow", truth_corners=scene["corners"], truth_text_mask=scene["text_mask"])
print(f"verdict: {result.verdict}")
print(f"corner error: {result.metrics['corner_error_px']:.1f}px")
print(f"ink recall: {result.metrics['ink_recall']:.3f} (precision {result.metrics['ink_precision']:.3f})")
print(f"warped page shape: {result.warped.shape}")
