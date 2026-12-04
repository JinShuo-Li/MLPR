from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs


packaging = Path(SPECPATH)
root = packaging.parent
assets = root / 'mlpr_gui/assets'

analysis = Analysis(
    [str(packaging / 'entry.py')],
    pathex=[str(root), str(root / 'src')],
    binaries=collect_dynamic_libs('torch'),
    datas=[(str(assets / 'scan_head.png'), 'mlpr_gui/assets'),
           (str(assets / 'mlpr.ico'), 'mlpr_gui/assets')],
    # best.pt stores a NumPy pickle reference that static analysis cannot see.
    hiddenimports=['lpr.image_input', 'lpr.infer', 'lpr.native_roi', 'lpr.model', 'lpr.tokenizer',
                   'numpy._core.multiarray'],
    excludes=['IPython', 'jupyter', 'matplotlib', 'paddle', 'pandas', 'pycocotools', 'pytest',
              'tensorboard', 'tkinter', 'triton'],
)
pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name='MLPR', icon=str(assets / 'mlpr.ico'),
          debug=False, bootloader_ignore_signals=False, strip=False, upx=False, console=False)
coll = COLLECT(exe, analysis.binaries, analysis.datas, strip=False, upx=False, name='MLPR')
