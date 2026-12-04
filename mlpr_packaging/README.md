# Build the Windows x64 release

From the repository root on Windows x64, use Python 3.12 to create the build environment. Put the team-issued checkpoint at `weights/best.pt` before running the build.

```powershell
py -3.12 -m venv .venv-mlpr
.\.venv-mlpr\Scripts\python.exe -m pip install -r .\mlpr_packaging\requirements-build.txt
.\.venv-mlpr\Scripts\python.exe mlpr_packaging/build.py
```

The script verifies the configured checkpoint, regenerates the icon, and builds a PyInstaller onedir package. It places the checkpoint, config, and release guide alongside the app. The build bundles the pinned CUDA 13.0 PyTorch runtime and also works in CPU mode. Rebuilding replaces `dist/MLPR`. Preserve any older release separately before rebuilding.

## Run an existing package

Extract the full ZIP or copy the whole `MLPR` folder to a writable location, then double-click `MLPR.exe`. Keep `_internal/`, `weights/best.pt`, and `config.json` next to the executable. The folder includes a usage guide. The package runs offline without a separate Python, PyTorch, or CUDA Toolkit installation. GPU mode requires an NVIDIA driver compatible with CUDA 13.0 and hardware with native BF16 support.
