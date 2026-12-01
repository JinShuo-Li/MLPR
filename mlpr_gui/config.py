"""External MLPR configuration shared by the desktop and the inference process."""

import json
import math
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


FROZEN = bool(getattr(sys, 'frozen', False))
SOURCE_ROOT = Path(__file__).resolve().parent.parent
APP_ROOT = Path(sys.executable).resolve().parent if FROZEN else SOURCE_ROOT
CONFIG_PATH = APP_ROOT / 'config.json'
DEVICES = ('auto', 'cpu', 'cuda')


class Config:
    def __init__(self, path=CONFIG_PATH):
        self.path = Path(path).resolve()
        self.data = json.loads(self.path.read_text(encoding='utf-8-sig'))
        self._validate()

    def _validate(self):
        if not isinstance(self.data, dict) or self.data.get('device') not in DEVICES:
            raise ValueError('config.json 的 device 必须为 auto、cpu 或 cuda。')
        for name in ('native_reading', 'preload', 'warmup'):
            if type(self.data.get(name)) is not bool:
                raise ValueError(f'config.json 的 {name} 必须为 true 或 false。')
        if not isinstance(self.data.get('weights'), str) or not self.data['weights'].strip():
            raise ValueError('config.json 的 weights 必须指定权重文件。')
        if not re.fullmatch(r'[0-9a-fA-F]{64}', str(self.data.get('weights_sha256', ''))):
            raise ValueError('config.json 的 weights_sha256 必须为 64 位十六进制摘要。')
        protocol = self.data.get('protocol')
        if not isinstance(protocol, dict):
            raise ValueError('config.json 缺少 protocol。')
        scales = protocol.get('scales')
        if not isinstance(scales, list) or not scales or not all(
            isinstance(size, list) and len(size) == 2 and all(type(x) is int and x > 0 for x in size)
            for size in scales
        ):
            raise ValueError('protocol.scales 必须包含有效的高度和宽度。')
        for name in ('beam_width', 'region_batch_size'):
            if type(protocol.get(name)) is not int or protocol[name] < 1:
                raise ValueError(f'protocol.{name} 必须为正整数。')
        value = protocol.get('threshold')
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('protocol.threshold 必须在 0 到 1 之间。')

    @property
    def device(self):
        return self.data['device']

    @property
    def checkpoint(self):
        return (self.path.parent / self.data['weights']).resolve()

    @property
    def protocol(self):
        settings = dict(self.data['protocol'])
        settings['image_size'] = settings['scales'][0]
        return settings

    def save_device(self, device):
        if device not in DEVICES:
            raise ValueError('无效的推理设备。')
        latest = Config(self.path)
        latest.data['device'] = device
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                prefix='.mlpr-config-', delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(latest.data, stream, ensure_ascii=False, indent=2)
                stream.write('\n')
                stream.close()
                temporary.replace(self.path)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)
        self.data['device'] = device
