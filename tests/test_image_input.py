from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from lpr.image_input import (ImageInputError, ImageLimits, load_image_file,
                            normalize_image, resized_shape)
from lpr import infer


@pytest.mark.parametrize('image,code', [
    (None, 'INVALID_TYPE'), ([], 'INVALID_TYPE'),
    (np.zeros((0, 4, 3), np.uint8), 'EMPTY_IMAGE'),
    (np.zeros((2, 3, 0), np.uint8), 'INVALID_CHANNELS'),
    (np.zeros((1, 2, 3, 4), np.uint8), 'INVALID_SHAPE'),
    (np.full((2, 3), np.nan), 'NONFINITE_IMAGE'),
    (np.full((2, 3), np.inf), 'NONFINITE_IMAGE'),
    (np.full((2, 3), -1), 'INVALID_RANGE'),
    (np.full((2, 3), 256.), 'INVALID_RANGE'),
    (np.zeros((2, 3), complex), 'INVALID_DTYPE'),
    (np.full((2, 3), 'x', object), 'INVALID_DTYPE'),
])
def test_reject_invalid_arrays(image, code):
    with pytest.raises(ImageInputError) as error:
        normalize_image(image)
    assert error.value.code == code


@pytest.mark.parametrize('dtype,value,expected', [
    (np.uint8, 127, 127), (np.uint16, 65535, 255),
    (np.float32, .5, 128), (np.float64, 128., 128),
    (np.bool_, True, 255), (np.int32, 123, 123),
])
def test_numeric_conversion(dtype, value, expected):
    result = normalize_image(np.full((3, 4), value, dtype))
    assert result.shape == (3, 4, 3) and result.dtype == np.uint8
    assert np.all(result == expected)


def test_explicit_float_range_rgb_alpha_and_noncontiguous_input():
    assert normalize_image(np.ones((2, 2)), float_range='byte').max() == 1
    with pytest.raises(ImageInputError):
        normalize_image(np.full((2, 2), 2.), float_range='unit')
    image = np.array([[[255, 0, 0, 255], [0, 0, 0, 0]]], np.uint8)
    original = image.copy()
    result = normalize_image(image, color_order='RGB')
    assert result.tolist() == [[[0, 0, 255], [255, 255, 255]]]
    assert np.array_equal(image, original)
    assert normalize_image(result[:, ::-1]).flags.c_contiguous
    assert np.all(normalize_image(np.zeros((2, 2, 2), np.uint8)) == 255)


@pytest.mark.parametrize('extension,mode', [
    ('jpg', 'RGB'), ('png', 'RGBA'), ('bmp', 'RGB'), ('webp', 'RGB'),
    ('tiff', 'RGB'), ('gif', 'P'), ('ppm', 'RGB'), ('pgm', 'L'),
    ('ico', 'RGBA'), ('jpg', 'CMYK'), ('png', 'P'),
])
def test_file_formats_and_unicode_path(tmp_path, extension, mode):
    path = tmp_path / ('\u56fe\u7247.' + extension)
    size = (32, 32) if extension == 'ico' else (32, 24)
    Image.new(mode, size).save(path)
    result = load_image_file(path)
    assert result.shape == (size[1], size[0], 3)
    assert result.dtype == np.uint8


def test_uint16_file_and_exif_orientation(tmp_path):
    path = tmp_path / 'depth.png'
    Image.fromarray(np.full((4, 8), 65535, np.uint16)).save(path)
    assert load_image_file(path).min() == 255
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / 'rotated.jpg'
    Image.new('RGB', (8, 4)).save(path, exif=exif)
    assert load_image_file(path).shape == (8, 4, 3)


@pytest.mark.parametrize('extension,xmp,expected_format', [
    ('mpo', b'', 'MPO'),
    ('jpg', b'', 'MPO'),
    ('jpg', b'<rdf:Description hdrgm:Version="1.0" />', 'JPEG'),
])
def test_mpf_uses_primary_image_with_exif(tmp_path, monkeypatch, extension, xmp, expected_format):
    Image.init()
    if 'MPO' not in Image.SAVE:
        pytest.skip('Pillow does not provide an MPO encoder')
    path = tmp_path / f'mpf.{extension}'
    exif = Image.Exif()
    exif[274] = 6
    Image.new('RGB', (16, 8), 'red').save(path, format='MPO', save_all=True,
        append_images=[Image.new('RGB', (8, 4), 'blue')], exif=exif, xmp=xmp)
    with Image.open(path) as image:
        if xmp and image.format == 'MPO':
            pytest.skip('This Pillow version treats HDR-tagged JPEG as MPO')
        assert image.format == expected_format and 'mp' in image.info
    monkeypatch.setattr(cv2, 'imdecode', lambda *args: pytest.fail('MPF reached OpenCV'))
    result = load_image_file(path)
    assert result.shape == (16, 8, 3)
    assert int(result[0, 0, 2]) > 240


@pytest.mark.parametrize('variant', ('opaque', 'transparent', 'sequence'))
def test_avif_first_frame_and_alpha(tmp_path, monkeypatch, variant):
    if Image.registered_extensions().get('.avif') != 'AVIF':
        pytest.skip('Pillow does not provide AVIF support')
    path = tmp_path / 'sample.avif'
    size = (16, 8)
    if variant == 'transparent':
        Image.new('RGBA', size, (255, 0, 0, 0)).save(path)
    elif variant == 'sequence':
        Image.new('RGB', size, 'red').save(path, save_all=True,
            append_images=[Image.new('RGB', size, 'blue')])
        with Image.open(path) as image:
            assert image.n_frames == 2
    else:
        Image.new('RGB', size, 'red').save(path)
    monkeypatch.setattr(cv2, 'imdecode', lambda *args: pytest.fail('AVIF reached OpenCV'))
    result = load_image_file(path)
    assert result.shape == (8, 16, 3) and result.dtype == np.uint8
    assert result.flags.c_contiguous
    if variant == 'transparent':
        assert np.all(result == 255)
    else:
        assert int(result[0, 0, 2]) > 240 and int(result[0, 0, 0]) < 20


def test_file_failures_and_limits_before_decode(tmp_path, monkeypatch):
    missing = tmp_path / 'missing.jpg'
    empty = tmp_path / 'empty.png'
    empty.touch()
    damaged = tmp_path / 'damaged.jpg'
    damaged.write_bytes(b'not an image')
    unsupported_encoding = tmp_path / 'encoded-as-tga.jpg'
    Image.new('RGB', (16, 8)).save(unsupported_encoding, format='TGA')
    for path, code in [(missing, 'FILE_NOT_FOUND'), (empty, 'EMPTY_FILE'),
                       (damaged, 'DECODE_FAILED'), (tmp_path / 'file.txt', 'UNSUPPORTED_EXTENSION'),
                       (unsupported_encoding, 'UNSUPPORTED_FORMAT'),
                       (tmp_path, 'INVALID_PATH')]:
        with pytest.raises(ImageInputError) as error:
            load_image_file(path)
        assert error.value.code == code
    path = tmp_path / 'large.png'
    Image.new('RGB', (40, 50)).save(path)
    def unexpected_decode(*args):
        pytest.fail('Oversize image reached pixel decoding')
    monkeypatch.setattr(cv2, 'imdecode', unexpected_decode)
    with pytest.raises(ImageInputError, match='exceeds') as error:
        load_image_file(path, limits=ImageLimits(max_pixels=100))
    assert error.value.code == 'IMAGE_TOO_LARGE'
    with pytest.raises(ImageInputError) as error:
        load_image_file(path, limits=ImageLimits(max_file_bytes=10))
    assert error.value.code == 'FILE_TOO_LARGE'


def test_truncated_png_and_first_animation_frame(tmp_path):
    path = tmp_path / 'truncated.png'
    Image.new('RGB', (32, 24)).save(path)
    path.write_bytes(path.read_bytes()[:40])
    with pytest.raises(ImageInputError):
        load_image_file(path)
    path = tmp_path / 'animation.gif'
    Image.new('RGB', (32, 24), 'red').save(path, save_all=True,
        append_images=[Image.new('RGB', (32, 24), 'blue')])
    assert load_image_file(path)[0, 0].tolist() == [0, 0, 255]


@pytest.mark.parametrize('shape', [(1, 32768), (32768, 1), (1, 1), (100, 200)])
def test_extreme_shapes_and_inverse_coordinates(shape):
    class FakeModel:
        native_roi = False
        def __call__(self, image, mask):
            h, w = shape
            nh, nw = resized_shape(h, w, [64, 96])
            assert mask.sum() == nh * nw
            return {'logits': torch.tensor([[[0., 10.]]]),
                    'boxes': torch.tensor([[[nw / 192, nh / 128, nw / 96, nh / 64]]]),
                    'quads': torch.tensor([[[[0., 0.], [nw / 96, 0.],
                                              [nw / 96, nh / 64], [0., nh / 64]]]])}
    # Mock only OCR: exercise actual resize, padding and coordinate inversion.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(infer, 'decode_regions', lambda *args: (['A'], [.9], [False]))
        result = infer.predict(FakeModel(), None, np.zeros((*shape, 3), np.uint8),
                               [64, 96], .5, 'cpu', protocol={'beam_width': 1})
    assert np.allclose(result[0]['bbox_xyxy'], [0, 0, shape[1], shape[0]])
    assert np.allclose(result[0]['quad'][2], [shape[1], shape[0]])


@pytest.mark.parametrize('shape', [(1, 32768), (32768, 1)])
def test_extreme_shape_native_crops(shape):
    from lpr.native_roi import attach_native_context, crop_native_regions
    nh, nw = resized_shape(*shape, [64, 96])
    outputs = {}
    attach_native_context(outputs, [{'native_image': np.zeros((*shape, 3), np.uint8),
                                    'resized_size': (nh, nw)}], (64, 96))
    quad = torch.tensor([[[0., 0.], [nw / 96, 0.],
                          [nw / 96, nh / 64], [0., nh / 64]]])
    crops, masks = crop_native_regions(outputs, torch.tensor([0]), quad)
    assert crops.shape == (1, 64, 256, 3) and masks.shape == (1, 64, 256)


def test_multiscale_decodes_file_once(tmp_path, monkeypatch):
    path = tmp_path / 'scene.png'
    Image.new('RGB', (32, 24)).save(path)
    original = cv2.imdecode
    calls = []
    def decode(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(cv2, 'imdecode', decode)
    monkeypatch.setattr(infer, 'predict', lambda *args, **kwargs: [])
    protocol = {'scales': [[64, 96], [128, 192]]}
    assert infer.predict_multiscale(None, None, path, protocol, .5, 'cpu') == []
    assert len(calls) == 1


def test_batch_keeps_bad_input_and_oom_distinct_from_empty_scene(tmp_path):
    good = tmp_path / 'good.png'
    Image.new('RGB', (8, 8)).save(good)
    bad = tmp_path / 'bad.png'
    bad.write_bytes(b'bad')
    records = infer.recognize_files([bad, good], lambda image: [])
    assert [r['status'] for r in records] == ['input_error', 'no_plates']
    def oom(image):
        raise torch.OutOfMemoryError('test')
    assert infer.recognize_files([good], oom)[0]['error']['code'] == 'OUT_OF_MEMORY'


def test_cli_rejects_bad_input_before_checkpoint_loading(tmp_path, monkeypatch):
    path = tmp_path / 'bad.png'
    path.write_bytes(b'bad')
    monkeypatch.setattr(sys, 'argv', ['infer', '--checkpoint', 'missing.pt',
                                    '--input', str(path), '--output', str(tmp_path / 'out.json')])
    monkeypatch.setattr(torch, 'load', lambda *args, **kwargs: pytest.fail('Checkpoint loaded too early'))
    with pytest.raises(SystemExit) as error:
        infer.main()
    assert error.value.code == 2


@pytest.mark.parametrize('threshold', [-1, 2, float('nan'), float('inf'), True])
def test_bad_threshold_rejected_before_inference(threshold):
    with pytest.raises(ImageInputError) as error:
        infer.predict(None, None, np.zeros((2, 2, 3), np.uint8), [64, 96], threshold)
    assert error.value.code == 'INVALID_THRESHOLD'


def test_cli_batch_saves_partial_results_and_nonzero_exit(tmp_path, monkeypatch):
    import json
    image_dir = tmp_path / 'images'
    image_dir.mkdir()
    Image.new('RGB', (8, 8)).save(image_dir / 'good.png')
    (image_dir / 'bad.txt').write_text('not an image')
    output = tmp_path / 'results.json'
    class Model:
        def to(self, device):
            return self
        def eval(self):
            return self
        def load_state_dict(self, state):
            pass
    state = {'vocabulary': {'characters': ['A']}, 'model_config': {},
             'model': {}, 'image_size': [64, 96]}
    monkeypatch.setattr(torch, 'load', lambda *args, **kwargs: state)
    monkeypatch.setattr(infer, 'PlateModel', lambda *args, **kwargs: Model())
    monkeypatch.setattr(infer, 'predict', lambda *args, **kwargs: [])
    monkeypatch.setattr(sys, 'argv', ['infer', '--checkpoint', 'mock.pt', '--device', 'cpu',
                                    '--input', str(image_dir), '--output', str(output)])
    with pytest.raises(SystemExit) as error:
        infer.main()
    assert error.value.code == 1
    results = json.loads(output.read_text())
    assert [record['status'] for record in results] == ['input_error', 'no_plates']


def test_programming_errors_are_not_converted_to_empty_predictions(tmp_path):
    image = tmp_path / 'good.png'
    Image.new('RGB', (8, 8)).save(image)
    def broken(image):
        raise KeyError('unexpected model field')
    with pytest.raises(KeyError):
        infer.recognize_files([image], broken)
