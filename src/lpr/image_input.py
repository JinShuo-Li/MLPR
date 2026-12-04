"""Bounded image loading and explicit conversion to contiguous uint8 BGR."""

from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_EXTENSIONS = frozenset({
    '.jpg', '.jpeg', '.jpe', '.jfif', '.mpo', '.png', '.bmp', '.dib', '.webp',
    '.tif', '.tiff', '.gif', '.jp2', '.j2k', '.jpf', '.jpx',
    '.pbm', '.pgm', '.ppm', '.pnm', '.ico',
})
SUPPORTED_FORMATS = frozenset({'JPEG', 'MPO', 'PNG', 'BMP', 'DIB', 'WEBP', 'TIFF',
                                'GIF', 'JPEG2000', 'PPM', 'ICO'})
# Pillow builds without a working AVIF plugin do not register this extension.
if Image.registered_extensions().get('.avif') == 'AVIF':
    SUPPORTED_EXTENSIONS |= {'.avif'}
    SUPPORTED_FORMATS |= {'AVIF'}


class ImageInputError(ValueError):
    """An expected input failure with a stable machine-readable code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ImageLimits:
    max_file_bytes: int = 64 * 1024 * 1024
    max_pixels: int = 40_000_000
    max_side: int = 32768

    def __post_init__(self):
        for value in (self.max_file_bytes, self.max_pixels, self.max_side):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError('Image limits must be positive integers')


DEFAULT_LIMITS = ImageLimits()


def check_dimensions(height, width, limits=DEFAULT_LIMITS):
    if height <= 0 or width <= 0:
        raise ImageInputError('EMPTY_IMAGE', 'Image height and width must be positive')
    if max(height, width) > limits.max_side or height * width > limits.max_pixels:
        raise ImageInputError('IMAGE_TOO_LARGE',
                              f'Image exceeds {limits.max_pixels} pixels or {limits.max_side} pixels per side')


def normalize_image(image, *, color_order='BGR', float_range='auto', limits=DEFAULT_LIMITS):
    """Accept HW/HWC arrays; scale uint16 and float unit/byte ranges explicitly.

    Float auto mode treats a maximum <= 1 as unit range, otherwise byte range.
    Two channels mean gray+alpha; four mean color+alpha. Alpha is composited
    over white. Signed integer arrays must already be in the byte range.
    """
    if not isinstance(image, np.ndarray):
        raise ImageInputError('INVALID_TYPE', 'Expected a NumPy image array')
    if image.ndim not in (2, 3):
        raise ImageInputError('INVALID_SHAPE', 'Expected an HW or HWC image, not a batch or CHW tensor')
    check_dimensions(*image.shape[:2], limits)
    if image.ndim == 3 and image.shape[2] not in (1, 2, 3, 4):
        raise ImageInputError('INVALID_CHANNELS', 'Expected 1, 2, 3, or 4 image channels')
    if color_order not in ('BGR', 'RGB') or float_range not in ('auto', 'unit', 'byte'):
        raise ImageInputError('INVALID_OPTIONS', 'Invalid color order or float range')
    if image.dtype == np.uint8:
        converted = image
    elif image.dtype == np.bool_:
        converted = image.astype(np.uint8) * 255
    elif image.dtype.kind == 'u' and image.dtype.itemsize == 2:
        converted = np.rint(image.astype(np.float32) / 257).astype(np.uint8)
    elif image.dtype.kind in 'iu':
        if image.min() < 0 or image.max() > 255:
            raise ImageInputError('INVALID_RANGE', 'Integer image values must be in [0, 255], or use uint16')
        converted = image.astype(np.uint8)
    elif image.dtype.kind == 'f':
        if not np.isfinite(image).all():
            raise ImageInputError('NONFINITE_IMAGE', 'Image contains NaN or infinity')
        lo, hi = float(image.min()), float(image.max())
        unit = float_range == 'unit' or (float_range == 'auto' and hi <= 1)
        if lo < 0 or hi > (1 if unit else 255):
            raise ImageInputError('INVALID_RANGE', 'Float image values must be in [0, 1] or [0, 255]')
        converted = np.rint(image.astype(np.float64) * (255 if unit else 1)).astype(np.uint8)
    else:
        raise ImageInputError('INVALID_DTYPE', 'Unsupported image dtype; expected real numeric pixels')
    if converted.ndim == 2:
        converted = converted[..., None]
    channels = converted.shape[2]
    if channels in (1, 2):
        colors = np.repeat(converted[..., :1], 3, axis=2)
    else:
        colors = converted[..., :3]
        if color_order == 'RGB':
            colors = colors[..., ::-1]
    if channels in (2, 4):
        alpha = converted[..., -1:].astype(np.float32) / 255
        colors = np.rint(colors * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(colors)


def load_image_file(path, *, limits=DEFAULT_LIMITS):
    """Read a local image once. Multi-frame files use their first frame.

    Pillow checks header dimensions before pixel allocation and applies EXIF
    orientation. OpenCV decodes ordinary modes; Pillow covers palette/CMYK
    and codecs unavailable in the installed OpenCV build.
    """
    if not isinstance(path, (str, os.PathLike)) or not os.fspath(path):
        raise ImageInputError('INVALID_PATH', 'Expected a nonempty local image path')
    path = Path(path)
    if path.is_dir():
        raise ImageInputError('INVALID_PATH', 'Expected an image file, not a directory')
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ImageInputError('UNSUPPORTED_EXTENSION', 'Unsupported image extension')
    try:
        with path.open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size
            if not size:
                raise ImageInputError('EMPTY_FILE', 'Image file is empty')
            if size > limits.max_file_bytes:
                raise ImageInputError('FILE_TOO_LARGE', f'Image exceeds {limits.max_file_bytes} bytes')
            data = stream.read(limits.max_file_bytes + 1)
        if len(data) > limits.max_file_bytes:
            raise ImageInputError('FILE_TOO_LARGE', 'Image grew beyond the file size limit')
    except FileNotFoundError as error:
        raise ImageInputError('FILE_NOT_FOUND', 'Image file does not exist') from error
    except IsADirectoryError as error:
        raise ImageInputError('INVALID_PATH', 'Expected an image file, not a directory') from error
    except (OSError, ValueError) as error:
        if isinstance(error, ImageInputError):
            raise
        raise ImageInputError('FILE_READ_ERROR', 'Cannot read image file') from error
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as header:
                check_dimensions(header.height, header.width, limits)
                if header.format not in SUPPORTED_FORMATS:
                    raise ImageInputError('UNSUPPORTED_FORMAT', 'Unsupported image content format')
                header.verify()
            with Image.open(BytesIO(data)) as source:
                # Use Pillow's primary image for MPO, JPEG with MPF metadata
                # (including HDR gain maps), and AVIF sequences.
                use_pillow = source.format in ('MPO', 'AVIF') or (
                    source.format == 'JPEG' and 'mp' in source.info)
                if use_pillow:
                    source.seek(0)
                # Force a complete first-frame decode before accepting the file.
                source.load()
                orientation = source.getexif().get(274, 1)
                if not use_pillow and source.mode in ('L', 'LA', 'RGB', 'RGBA') and orientation == 1:
                    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
                    if decoded is not None:
                        return normalize_image(decoded, limits=limits)
                oriented = ImageOps.exif_transpose(source)
                if oriented.mode.startswith('I;16') or oriented.mode in ('I', 'F'):
                    return normalize_image(np.asarray(oriented), limits=limits)
                mode = 'RGBA' if 'A' in oriented.getbands() or 'transparency' in oriented.info else 'RGB'
                return normalize_image(np.asarray(oriented.convert(mode)), color_order='RGB', limits=limits)
    except ImageInputError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ImageInputError('IMAGE_TOO_LARGE', 'Image exceeds decoder pixel limits') from error
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError, cv2.error) as error:
        raise ImageInputError('DECODE_FAILED', 'File is not a supported readable image or is damaged') from error


def prepare_image(source, *, color_order='BGR', float_range='auto', limits=DEFAULT_LIMITS):
    if isinstance(source, (str, os.PathLike)):
        return load_image_file(source, limits=limits)
    return normalize_image(source, color_order=color_order, float_range=float_range, limits=limits)


def resized_shape(height, width, image_size):
    """Keep rounded, nonzero dimensions for invertible letterbox coordinates."""
    if (not isinstance(image_size, (list, tuple)) or len(image_size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in image_size)):
        raise ImageInputError('INVALID_IMAGE_SIZE', 'Model image size must contain two positive integers')
    oh, ow = image_size
    scale = min(oh / height, ow / width)
    return max(1, min(oh, round(height * scale))), max(1, min(ow, round(width * scale)))
