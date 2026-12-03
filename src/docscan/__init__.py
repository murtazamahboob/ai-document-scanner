"""AI Document Scanner: detect, rectify and enhance photographed pages.

Offline, deterministic, pure NumPy + standard library. No model, no API
key, no camera — the bundled scenes are synthetic, so every result is
exactly reproducible and scored against ground truth.
"""

from .pipeline import ScanResult, batch_scan, scan_document, summarise
from .synthetic import make_page, make_scene, scene_names

__all__ = [
    "ScanResult",
    "batch_scan",
    "make_page",
    "make_scene",
    "scan_document",
    "scene_names",
    "summarise",
]

__version__ = "1.0.0"
