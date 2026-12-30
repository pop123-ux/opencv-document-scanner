# OpenCV Document Scanner

[![CI](https://github.com/pop123-ux/opencv-document-scanner/actions/workflows/ci.yml/badge.svg)](https://github.com/pop123-ux/opencv-document-scanner/actions/workflows/ci.yml)

A clean, portfolio-ready document scanner built with Python and OpenCV. It detects a document in a photo, corrects the perspective, and exports a readable scan in black-and-white, grayscale, or enhanced color.

## Features

- Automatic document contour detection
- Four-point perspective correction
- Black-and-white adaptive thresholding for crisp scans
- Grayscale and color enhancement modes
- Single-image and batch folder processing
- Small reusable Python package plus CLI

## Demo

```bash
docscanner examples/sample-document.png --mode bw -o scans/sample_scan.png
```

Input photos can be taken from a phone at an angle. The scanner will find the strongest rectangular page-like contour and flatten it.

## Installation

```bash
git clone https://github.com/pop123-ux/opencv-document-scanner.git
cd opencv-document-scanner
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Usage

Scan one image:

```bash
docscanner path\to\photo.jpg -o scans\photo_scan.png
```

Scan every supported image in a folder:

```bash
docscanner path\to\photos -o scans --mode color
```

Available modes:

- `bw`: high-contrast black-and-white scan, best for receipts and printed pages
- `gray`: equalized grayscale scan
- `color`: perspective-corrected scan with contrast enhancement

You can also run the compatibility script directly:

```bash
python doc_scanner.py path\to\photo.jpg -o scans\photo_scan.png
```

## Project Structure

```text
.
|-- src/docscanner/
|   |-- cli.py
|   |-- homography.py
|   `-- scanner.py
|-- tests/
|-- examples/
|-- doc_scanner.py
`-- utils.py
```

## How It Works

1. Resize large images for faster contour detection.
2. Convert to grayscale, blur, run Canny edge detection, and close gaps.
3. Find the largest four-point contour.
4. Order corners consistently and apply a perspective transform (see below).
5. Enhance the flattened scan for readability.

## Perspective Correction

The homography and the warp are written from scratch in `src/docscanner/homography.py`, without `cv2.getPerspectiveTransform` or `cv2.warpPerspective`.

**Direct linear transformation.** A homography $H$ maps a point $(x, y)$ to $(u, v)$ through homogeneous coordinates:

$$u = \frac{h_1 x + h_2 y + h_3}{h_7 x + h_8 y + h_9}, \qquad v = \frac{h_4 x + h_5 y + h_6}{h_7 x + h_8 y + h_9}$$

Multiplying out the denominator gives two equations per corner that are linear in $h$. Four corners give an 8 by 9 system $Ah = 0$, and $h$ is the right singular vector of $A$ that spans its null space.

**Hartley normalization.** Pixel coordinates put values near 1 and near a million in the same matrix. Each point set is first moved to its centroid and scaled to a mean distance of $\sqrt{2}$, then the normalization is undone on the result.

**Inverse mapping with bilinear sampling.** Each output pixel is mapped back through $H^{-1}$ into the photo, so the output has no holes. The position usually falls between four pixels, which are blended by their distance to it. Outside the photo counts as black.

**Agreement with OpenCV.** Same four corners, 440 by 360 output, 3-channel images, differences in grey levels (0 to 255):

| Image | OpenCV 5.1: mean / max | OpenCV 4.8: mean / max |
|---|---|---|
| Synthetic document | 0.00002 / 1 | 0.033 / 5 |
| `examples/sample-document.png` | 0.00003 / 1 | 0.036 / 5 |
| Random noise | 0.0008 / 1 | 0.83 / 7 |

OpenCV 4.8 rounds sample positions to 1/32 pixel, which accounts for its larger differences.

**Cost.** The NumPy warp is much slower than OpenCV's: about 1.3 to 1.5 s against under 0.02 s for a 3000 by 2000 output from a 4000 by 3000 photo, on a 4-core cloud machine.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT

## 🔗 More

- Author: [@pop123-ux](https://github.com/pop123-ux)
- Medium write-ups: [medium.com/@Pop123](https://medium.com/@Pop123)
