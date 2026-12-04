"""Run the verified model on the main thread of the isolated inference process."""

import base64
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

from .backend import Engine, SourceImage, configure_workspace
from .config import Config


def _stream(current, handle_kind, mode):
    if current is not None:
        return current
    import ctypes
    import msvcrt
    from ctypes import wintypes

    # The windowed PyInstaller bootloader leaves Python's streams unset even
    # when the launcher supplied real standard input/output pipe handles.
    get_handle = ctypes.windll.kernel32.GetStdHandle
    get_handle.argtypes = [wintypes.DWORD]
    get_handle.restype = wintypes.HANDLE
    handle = get_handle(handle_kind & 0xffffffff)
    if handle not in (None, ctypes.c_void_p(-1).value):
        return os.fdopen(msvcrt.open_osfhandle(handle, os.O_BINARY), mode, encoding='utf-8', buffering=1)
    return open(os.devnull, mode, encoding='utf-8')


def main(args):
    channel = sys.stdout
    if sys.platform == 'win32':
        import ctypes

        # Report a native worker crash to the GUI without a Windows dialog.
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
        sys.stdin = _stream(sys.stdin, -10, 'r')
        channel = _stream(channel, -11, 'w')
        sys.stderr = _stream(sys.stderr, -12, 'w')
    sys.stdout = sys.stderr
    configure_workspace()

    def send(event, **fields):
        print(json.dumps({'event': event, **fields}), file=channel, flush=True)

    def report_error(exc, code=None):
        logging.exception('MLPR backend request failed')
        send('error', type=type(exc).__name__, message=str(exc), code=code)

    try:
        config = Config(args[0])
        engine = Engine(Path(args[1]) if len(args) > 1 else None, config=config)
        send('ready', gpu=engine.probe())
    except Exception as exc:
        report_error(exc)
        return

    for line in sys.stdin:
        try:
            request = json.loads(line)
            device = request['device']

            def stage(name):
                send('stage', stage=name)

            if request['operation'] == 'prepare':
                engine.prepare(device, stage)
                send('prepared')
                continue
            path = Path(request['path'])
            source = SourceImage(path, np.load(path, allow_pickle=False))
            result = engine.recognize(source, device, stage)
            plates = [{'prediction': plate.prediction, 'color': plate.color,
                       'crop': base64.b64encode(plate.crop_rgb.tobytes()).decode('ascii')
                       if plate.crop_rgb is not None else None} for plate in result.plates]
            send('result', plates=plates, device=result.device, elapsed_ms=result.elapsed_ms)
        except (engine.torch.OutOfMemoryError, MemoryError) as exc:
            report_error(exc, 'OUT_OF_MEMORY')
        except Exception as exc:
            report_error(exc, getattr(exc, 'code', None))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
