"""Desktop image I/O and a device-local cache for the upstream MLPR inference API."""

import base64
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from .plate_color import plate_color
from .config import APP_ROOT, FROZEN, SOURCE_ROOT, Config

ROOT = SOURCE_ROOT
INPUT_MESSAGES = {
    'UNSUPPORTED_EXTENSION': '不支持此文件扩展名。',
    'UNSUPPORTED_FORMAT': '不支持此文件的实际图像编码。',
    'EMPTY_FILE': '图片文件为空。',
    'FILE_NOT_FOUND': '图片文件不存在。',
    'INVALID_PATH': '请选择一张本地图片。',
    'FILE_TOO_LARGE': '图片文件超过大小限制。',
    'IMAGE_TOO_LARGE': '图片边长或像素数超过限制。',
    'DECODE_FAILED': '图片解码失败，文件可能已损坏。',
}


@dataclass(frozen=True)
class SourceImage:
    path: Path
    bgr: np.ndarray


@dataclass(frozen=True)
class Plate:
    prediction: dict
    crop_rgb: np.ndarray | None
    color: str = 'unknown'


@dataclass(frozen=True)
class Recognition:
    plates: list[Plate]
    device: str
    elapsed_ms: float


def read_image(path):
    from lpr.image_input import ImageInputError, ImageLimits, prepare_image

    path = Path(path)
    try:
        # OpenCV's native perspective warp requires both sides to be below SHRT_MAX.
        limits = ImageLimits(max_side=np.iinfo(np.int16).max - 1)
        return SourceImage(path, prepare_image(path, limits=limits))
    except ImageInputError as exc:
        raise ValueError(INPUT_MESSAGES.get(exc.code, '无法读取图片。')) from exc


class Engine:
    def __init__(self, checkpoint=None, *, config=None):
        self.config = config or Config()
        self.checkpoint = Path(checkpoint) if checkpoint is not None else self.config.checkpoint
        self.models = {}
        self.protocol = self.config.protocol
        self.warmed = set()
        self.torch = None
        self.verified = False

    def probe(self):
        import torch

        if self.torch is None:
            torch.set_num_threads(8)
            cv2.setNumThreads(1)
            self.torch = torch
        try:
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False):
                # Exercise a shipped CUDA kernel as an additional runtime compatibility check.
                (torch.zeros(1, device='cuda') + 1).item()
                return torch.cuda.get_device_name()
        except (RuntimeError, OSError):
            pass
        return None

    def _load(self, device):
        from lpr.model import PlateModel
        from lpr.tokenizer import Tokenizer

        if not self.verified:
            with self.checkpoint.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != self.config.data['weights_sha256'].lower():
                raise ValueError('权重校验失败，请检查 config.json 中的权重路径与摘要。')
            self.verified = True
        state = self.torch.load(self.checkpoint, map_location='cpu', weights_only=False)
        tokenizer = Tokenizer(**state['vocabulary'])
        if self.config.data['native_reading'] and not state['model_config'].get('native_roi'):
            raise ValueError('当前权重不包含 Native Reading 模块。')
        model = PlateModel(len(tokenizer), pretrained=False, **state['model_config'])
        model.load_state_dict(state['model'], strict=True)
        model.native_roi = self.config.data['native_reading']
        model = model.to(device).eval()
        return model, tokenizer

    def _model(self, device, stage):
        if device not in self.models:
            stage('loading')
            self.models[device] = self._load(device)
        return self.models[device]

    def prepare(self, device, stage):
        if self.config.data['preload']:
            model, tokenizer = self._model(device, stage)
            if self.config.data['warmup'] and device not in self.warmed:
                stage('warming')
                # Warm the detector and text decoder without a dataset image.
                image = np.full((512, 896, 3), 124, dtype=np.uint8)
                cv2.rectangle(image, (338, 269), (558, 323), (175, 56, 12), cv2.FILLED)
                cv2.rectangle(image, (341, 272), (555, 320), (240, 240, 240), 1)
                cv2.putText(image, 'AB12345', (351, 307), cv2.FONT_HERSHEY_SIMPLEX,
                            1.22, (250, 250, 250), 2, cv2.LINE_AA)
                self._predict(image, model, tokenizer, device)
                self.warmed.add(device)

    def recognize(self, source, device, stage):
        model, tokenizer = self._model(device, stage)
        stage('recognizing')
        predictions, elapsed_ms = self._predict(source.bgr, model, tokenizer, device)
        return Recognition(self._attach_crops(source, predictions), device, elapsed_ms)

    def _predict(self, image, model, tokenizer, device):
        from lpr.infer import predict_multiscale

        if device == 'cuda':
            self.torch.cuda.synchronize()
        start = perf_counter()
        predictions = predict_multiscale(model, tokenizer, image, self.protocol,
                                         self.protocol['threshold'], device)
        if device == 'cuda':
            self.torch.cuda.synchronize()
        elapsed_ms = (perf_counter() - start) * 1000
        return predictions, elapsed_ms

    def _attach_crops(self, source, predictions):
        from lpr.native_roi import crop_native_regions

        if not predictions:
            return []
        rgb = cv2.cvtColor(source.bgr, cv2.COLOR_BGR2RGB)
        context = {'native_images': [rgb], 'native_factors': np.ones((1, 2), dtype=np.float32)}
        quads = self.torch.tensor([pred['quad'] for pred in predictions], dtype=self.torch.float32)
        rows = self.torch.zeros(len(predictions), dtype=self.torch.long)
        crops, masks = crop_native_regions(context, rows, quads)
        plates = []
        for prediction, crop, mask in zip(predictions, crops, masks):
            region = crop if mask.any() else None
            plates.append(Plate(prediction, region, plate_color(region)))
        return plates


class EngineClient:
    """Keep the Torch runtime in a child process and call it from the Qt worker thread."""

    def __init__(self, checkpoint=None, *, config=None):
        self.config = config or Config()
        self.checkpoint = checkpoint
        self.process = None
        self.gpu_name = None

    def probe(self):
        if self.process is not None and self.process.poll() is None:
            return self.gpu_name
        self.close()
        environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONDONTWRITEBYTECODE': '1'}
        command = ([sys.executable] if FROZEN else [sys.executable, '-X', 'faulthandler', '-u', '-m', 'mlpr_gui'])
        command.extend(['--mlpr-worker', str(self.config.path)])
        if self.checkpoint is not None:
            command.append(str(Path(self.checkpoint).resolve()))
        self.process = subprocess.Popen(
            command, cwd=APP_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8',
            env=environment, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
        try:
            message = self._read()
            self._check_error(message)
            self.gpu_name = message['gpu']
        except Exception:
            self.close()
            raise
        return self.gpu_name

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            self._backend_stopped()
        return json.loads(line)

    def _backend_stopped(self):
        code = self.process.poll()
        self.close()
        suffix = '' if code is None else f'（{code}）'
        raise ValueError(f'推理后台已退出{suffix}，可重新识别以重启。')

    @staticmethod
    def _check_error(message):
        if message['event'] != 'error':
            return
        if message['type'] == 'FileNotFoundError':
            raise FileNotFoundError(message['message'])
        if message.get('code') == 'OUT_OF_MEMORY':
            raise MemoryError('推理内存不足，可在设置中切换设备后重试。')
        if message['type'] in ('ValueError', 'ImageInputError'):
            raise ValueError(message['message'])
        raise RuntimeError(message['message'])

    def _request(self, request, stage):
        try:
            self.process.stdin.write(json.dumps(request) + '\n')
            self.process.stdin.flush()
        except OSError:
            self._backend_stopped()
        message = self._read()
        while message['event'] == 'stage':
            stage(message['stage'])
            message = self._read()
        self._check_error(message)
        return message

    def prepare(self, device, stage):
        self.probe()
        self._request({'operation': 'prepare', 'device': device}, stage)

    def recognize(self, source, device, stage):
        if not self.probe() and device == 'cuda':
            device = 'cpu'
        # Transfer the imported pixel snapshot without encoding or decoding an image again.
        with TemporaryDirectory(prefix='mlpr-image-') as folder:
            staged = Path(folder) / 'input.npy'
            np.save(staged, source.bgr, allow_pickle=False)
            message = self._request({'operation': 'recognize', 'path': str(staged), 'device': device}, stage)
        plates = []
        for record in message['plates']:
            data = record['crop']
            crop = np.frombuffer(base64.b64decode(data), dtype=np.uint8).reshape(64, 256, 3) if data else None
            plates.append(Plate(record['prediction'], crop, record.get('color', 'unknown')))
        return Recognition(plates, message['device'], message['elapsed_ms'])

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            process.stdout.close()


def configure_workspace():
    if not FROZEN:
        source = str(ROOT / 'src')
        if source not in sys.path:
            sys.path.insert(0, source)
