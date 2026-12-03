# AI Document Scanner

**Photograph a page, get a clean scan back.** Point the scanner at a photo of a
printed page — taken at an angle, under a shadow, in dim light — and it finds
the page, flattens the perspective, removes the uneven lighting and binarises
the text into a crisp black-and-white scan. Pure NumPy + Python standard
library, offline, deterministic, no model, no API key, no camera needed: the
bundled scenes are synthetic, so every result is exactly reproducible and
scored against ground truth.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-43%2F43-brightgreen)](#tests)

## How it works

| Step | What happens | How |
|---|---|---|
| **Detect** | Find the page quadrilateral | Blur → Otsu threshold (bright paper vs dark desk) → largest bright component → convex hull → Ramer–Douglas–Peucker to 4 corners → corners refined by intersecting fitted edge lines |
| **Rectify** | Flatten the perspective | 8-point DLT homography + bilinear warp back to a flat page |
| **Enhance** | Remove shadows and uneven light | Divide by a large-scale blurred background estimate, then percentile contrast stretch |
| **Binarise** | Crisp black-and-white text | Adaptive threshold: a pixel is ink when clearly darker than its local neighbourhood |
| **Judge** | PASS / REVIEW verdict | Page found, sane area fraction, skew ≤ 35°, real contrast, ink fraction in range, ink recall ≥ 0.85 when truth is known |

Two details that make the detection work: the blur used before thresholding
chamfers sharp corners, so corners are refined by fitting lines to hull
points 8–40 px *away* from each corner and intersecting them; and the page's
outer boundary is separated from the edges of dark text bars inside the page,
which would otherwise corrupt the fit.

## Demo results

Five synthetic scenes (straight-on, rotated 12°, perspective tilt, heavy
diagonal shadow, dim + noisy), each scored against its ground-truth corners
and text mask (ink recall/precision use a 1 px boundary tolerance, since the
warp's bilinear resampling softens ink edges by ~1 px):

```text
 straight: PASS   corner err   0.0px  ink recall 1.000  precision 1.000  skew   0.0deg  sharpness 1721 -> 2494
  rotated: PASS   corner err   3.5px  ink recall 0.999  precision 0.983  skew  12.6deg  sharpness 1787 -> 2582
   tilted: PASS   corner err   4.7px  ink recall 0.997  precision 0.927  skew  -7.1deg  sharpness 1446 -> 2030
   shadow: PASS   corner err   1.1px  ink recall 1.000  precision 1.000  skew   1.5deg  sharpness 1058 -> 1422
      dim: PASS   corner err   1.2px  ink recall 1.000  precision 0.993  skew   3.0deg  sharpness  623 -> 1949

5/5 scenes PASS; worst corner error 4.7px, mean ink recall 0.999
```

With a perfect (ground-truth) warp the binariser alone scores ink recall
1.000 and precision 0.92+, so the remaining error is corner placement, not
the enhancement — and corners are within 5 px on a 760 px photo.

## Quick start

```bash
pip install -r requirements.txt   # numpy + pytest only
python demo.py                    # the 5-scene demo; writes outputs/
docscan scan photo.png --out-dir outputs   # scan your own PNG photo
docscan benchmark                 # batch summary as JSON
docscan report --output outputs/report.html  # HTML report with ASCII pages
```

`docscan scan` writes three PNGs per photo: `.warped.png` (rectified page),
`.enhanced.png` (de-shadowed, contrast-stretched) and `.binary.png`
(black-and-white scan), and prints the metrics as JSON. It exits non-zero
when the verdict is REVIEW.

```python
from docscan import make_scene, scan_document

scene = make_scene("shadow")
result = scan_document(scene["photo"], truth_corners=scene["corners"],
                       truth_text_mask=scene["text_mask"])
print(result.verdict)                        # PASS
print(result.metrics["corner_error_px"])     # 1.1
print(result.metrics["ink_recall"])          # 1.0
```

## Project layout

```text
src/docscan/
  geometry.py    order points, DLT homography, bilinear perspective warp
  synthetic.py   synthetic printed pages + photographed scenes (ground truth)
  detect.py      Otsu, largest component, convex hull, RDP quad, line-fit corners
  enhance.py     illumination correction, adaptive binarise, sharpness, ink scores
  pipeline.py    scan_document(), batch_scan(), PASS/REVIEW verdict
  io_png.py      minimal grayscale PNG reader/writer (stdlib only)
  report.py      HTML report + ASCII thumbnails
  cli.py         docscan scan|demo|benchmark|report
tests/           43 tests: geometry, detection, enhancement, pipeline, I/O + CLI
demo.py          5-scene demo (also the source of the numbers above)
examples/usage.py
```

## Tests

```bash
python -m pytest tests -q
# 43 passed
```

Verified twice, the second time in a fresh virtualenv from
`requirements.txt` only, with identical demo output.

## Honest limitations

- **Grayscale, single page, dark background.** The detector assumes the page
  is the bright region on a darker desk; a white desk or a second page in
  frame will confuse it, and it returns REVIEW rather than guessing.
- **Synthetic scenes only.** No real documents are bundled — the demo page is
  generated text bars, a heading and a ruled table. Real photos add glare,
  folds and curved pages, which this version does not model.
- **1 px edge tolerance.** Ink recall/precision are scored with a 1 px
  boundary tolerance; exact-pixel scores are ~0.87–0.93 on rotated/tilted
  scenes because the warp softens ink edges.
- **No OCR.** The output is a clean binary image, not recognised text —
  that is a deliberate scope line for this project.

## License

MIT — see [LICENSE](LICENSE).
