"""HTML report with an ASCII thumbnail of each scanned page."""

from __future__ import annotations

import numpy as np

from .pipeline import ScanResult

_CHARS = " .:-=+*#%@"


def ascii_thumbnail(binary: np.ndarray, width: int = 48) -> str:
    """Downsample a binary image to a small ASCII picture (ink = ``#``)."""
    img = np.asarray(binary, dtype=np.float64)
    h, w = img.shape
    step_y = max(1, h // 28)
    step_x = max(1, w // width)
    small = img[::step_y, ::step_x]
    lines = []
    for row in small:
        lines.append("".join(_CHARS[min(9, int(v * 10))] if v > 0 else " " for v in (row > 0.5)))
    return "\n".join(lines)


def report_html(results: list[ScanResult]) -> str:
    """Self-contained HTML report for a batch of scans."""
    rows = []
    for r in results:
        m = r.metrics
        rows.append(
            "<tr>"
            f"<td>{r.name}</td><td>{r.verdict}</td>"
            f"<td>{m.get('corner_error_px', float('nan')):.1f}</td>"
            f"<td>{m.get('ink_recall', float('nan')):.3f}</td>"
            f"<td>{m.get('ink_precision', float('nan')):.3f}</td>"
            f"<td>{m['skew_deg']:.1f}&deg;</td>"
            f"<td>{m['sharpness_before']:.0f} &rarr; {m['sharpness_after']:.0f}</td>"
            "</tr>"
        )
    thumbs = "".join(
        f"<h3>{r.name} ({r.verdict})</h3><pre>{ascii_thumbnail(r.binary)}</pre>" for r in results
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>AI Document Scanner — report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:left}}
pre{{background:#111;color:#eee;padding:1em;overflow:auto;font-size:9px;line-height:1}}</style>
</head><body>
<h1>AI Document Scanner — batch report</h1>
<table><tr><th>scene</th><th>verdict</th><th>corner err (px)</th>
<th>ink recall</th><th>ink precision</th><th>skew</th><th>sharpness</th></tr>
{''.join(rows)}</table>
<h2>Binarised pages</h2>
{thumbs}
<p>Generated offline by <code>docscan</code> from synthetic scenes only — no real documents.</p>
</body></html>
"""
