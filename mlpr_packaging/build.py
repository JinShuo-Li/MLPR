"""Create the Windows x64 onedir release and copy its external configuration and weights."""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path


PACKAGING = Path(__file__).resolve().parent
ROOT = PACKAGING.parent
DIST = ROOT / 'dist'


def main():
    if sys.platform != 'win32' or struct.calcsize('P') != 8:
        raise SystemExit('Use a Windows 64-bit build interpreter.')
    import torch

    if torch.version.cuda != '13.0':
        raise SystemExit('The CPU/CUDA package requires the CUDA 13.0 PyTorch build.')
    config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8-sig'))
    weights = (ROOT / config['weights']).resolve()
    with weights.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != config['weights_sha256'].lower():
            raise SystemExit('Weights do not match config.json.')
    subprocess.run([sys.executable, str(PACKAGING / 'make_icon.py')], check=True, cwd=ROOT)
    env = dict(os.environ)
    local_bin = Path(sys.base_prefix) / 'Library/bin'
    if local_bin.is_dir():
        env['PATH'] = str(local_bin) + os.pathsep + env.get('PATH', '')
    subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--distpath', str(DIST),
                    '--workpath', str(PACKAGING / 'work'), str(PACKAGING / 'MLPR.spec')],
                   check=True, cwd=ROOT, env=env)
    release = DIST / 'MLPR'
    (release / 'weights').mkdir(exist_ok=True)
    shutil.copy2(weights, release / 'weights/best.pt')
    config.update(device='auto', weights='weights/best.pt')
    (release / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    shutil.copy2(PACKAGING / 'README.txt', release / 'README.txt')
    print(release)


if __name__ == '__main__':
    main()
