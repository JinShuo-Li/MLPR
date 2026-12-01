"""Prepare the desktop dependency in an existing source environment."""

from importlib import import_module, invalidate_caches
from importlib.util import find_spec
import subprocess
import sys

from .config import SOURCE_ROOT, Config


MODEL_MODULES = ('torch', 'torchvision', 'timm', 'scipy', 'cv2', 'numpy', 'PIL', 'yaml')
QT_MODULES = {'PySide6', 'PySide6.QtWidgets', 'shiboken6'}


def ensure_qt():
    try:
        import_module('PySide6.QtWidgets')
        return
    except ModuleNotFoundError as error:
        if error.name not in QT_MODULES:
            raise
    print('Installing the missing MLPR desktop dependency...', flush=True)
    requirements = SOURCE_ROOT / 'mlpr_gui/requirements-gui.txt'
    subprocess.run([sys.executable, '-m', 'pip', '--disable-pip-version-check',
                    'install', '-r', str(requirements)], check=True)
    invalidate_caches()
    import_module('PySide6.QtWidgets')


def main():
    try:
        if sys.version_info < (3, 11):
            raise ValueError('MLPR requires Python 3.11 or newer (tested with Python 3.12).')
        config = Config()
        if not config.checkpoint.is_file():
            raise ValueError(f'Model weights are missing: {config.checkpoint}. '
                             'Place the team-issued best.pt there or check config.json.')
        missing = [name for name in MODEL_MODULES if find_spec(name) is None]
        if missing:
            raise ValueError(f'Model environment incomplete ({", ".join(missing)} missing) in {sys.executable}. '
                             'Activate the existing MLPR model environment and rerun Start_MLPR_GUI.bat.')
        ensure_qt()
    except (ValueError, OSError, ImportError, subprocess.CalledProcessError) as error:
        print(f'MLPR startup failed: {error}', file=sys.stderr)
        return 1

    from .window import main as run_gui

    return run_gui()


if __name__ == '__main__':
    raise SystemExit(main())
