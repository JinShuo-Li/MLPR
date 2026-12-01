# Image input and error handling

`lpr.infer.predict` and `predict_multiscale` accept a local image path or a
NumPy array. Existing path calls remain valid. Geometry returned by inference
uses the decoded, EXIF-oriented image coordinates.

## Supported inputs

Files: JPEG/JFIF, PNG, BMP/DIB, WebP, TIFF, GIF, JPEG 2000, PBM/PGM/PPM/PNM,
and ICO. Actual support also depends on the installed Pillow/OpenCV codecs.
Both the extension and decoded content must belong to supported image families;
extension/content equality is not required. Renaming arbitrary text to `.jpg`
does not make it a valid image. Animated and multi-page files use the first frame.
EXIF orientation is applied. Palette, CMYK and transparent images are supported.
Alpha is composited over white before inference. No network URLs are fetched.

Arrays: HW grayscale or HWC with 1 (gray), 2 (gray+alpha), 3 (color), or 4
(color+alpha) channels. Color defaults to BGR/BGRA; use `color_order='RGB'`
for RGB/RGBA. Array color order cannot be inferred from pixel values.

- `uint8`: unchanged pixel range.
- `uint16`: fixed full-range scaling from 0..65535 to 0..255.
- Boolean: false/true become 0/255.
- Other integer dtypes: accepted only when every value is in 0..255.
- Floating point: finite, nonnegative values only. `float_range='auto'`
  interprets a maximum <= 1 as unit range and otherwise accepts byte range
  up to 255. Use `float_range='unit'` or `'byte'` to resolve ambiguity.
- Object, complex, string, batched and non-HWC image arrays are rejected.

Conversion does not modify the caller's array. Noncontiguous array views are
accepted and converted into contiguous uint8 BGR. Small, blurred, dark, empty-scene
and unusual-aspect images are not rejected based on content or recognition quality.

```python
import cv2
from lpr.infer import predict

image = cv2.imread('scene.jpg')
predictions = predict(model, tokenizer, image, [512, 896], 0.8, device='cuda')
```

## Resource limits and extreme shapes

Defaults: 64 MiB per file, 40 million decoded pixels, 32768 pixels per side.
File reads are bounded; dimensions are checked in the image header before full
decoding and again on arrays. These are resource limits, not accuracy guarantees.
All aspect ratios within these limits are accepted. Letterbox dimensions are
rounded and clamped to at least one pixel, and inverse coordinates use the actual
rounded height and width. A one-pixel-high resized scene is valid computationally
but may contain too little information to recognize.

Use `ImageLimits` and the `limits=` keyword in Python, or CLI options:

```powershell
python -m lpr.infer --checkpoint checkpoints/best.pt --input images --output runs/results.json --max-file-mib 64 --max-pixels 40000000 --max-side 32768
```

Multiscale inference decodes the image once and shares it between scales. Existing
deduplication and score filtering are preserved.

## Failure contract

Python input failures raise `ImageInputError`, a `ValueError` subclass with a
stable `.code` and an English diagnostic message. Examples include `INVALID_TYPE`,
`INVALID_SHAPE`, `INVALID_CHANNELS`, `INVALID_DTYPE`, `INVALID_RANGE`,
`NONFINITE_IMAGE`, `INVALID_PATH`, `FILE_NOT_FOUND`, `FILE_READ_ERROR`,
`EMPTY_FILE`, `UNSUPPORTED_FORMAT`, `DECODE_FAILED`, `FILE_TOO_LARGE`,
`IMAGE_TOO_LARGE`, `INVALID_THRESHOLD`, and `INVALID_IMAGE_SIZE`.

Directory CLI processing is nonrecursive and records every regular file, including
unsupported ones. One bad file does not discard successful results. Each JSON
record preserves `image` and `predictions`, and adds `status`:

- `ok`: accepted detections exist.
- `no_plates`: successful inference with no accepted detections.
- `input_error`: rejected input; `error` contains `code` and `message`.
- `inference_error`: device-memory or runtime failure; not an empty scene.

CLI exit codes: 0 for success, 1 when per-file failures are saved, 2 for setup,
single-file preflight, or output-write failures. Model initialization failures
stop the run; full diagnostics are logged. No silent CPU fallback or confidence
threshold change is performed. Unexpected programming errors propagate rather
than being replaced with empty predictions.

The dataset/training/evaluation readers retain their existing preprocessing.
This document describes the public inference entry points, not a change to frozen
benchmark protocols or training augmentation.
