# Build the Windows x64 release

Set up the environment and released weights as described in the [desktop guide](../mlpr_gui/README.md). From the repository root, run:

```powershell
.\.venv-mlpr\Scripts\python.exe mlpr_packaging/build.py
```

The script regenerates the icon, builds the PyInstaller onedir package, verifies the configured checkpoint, and includes the checkpoint and release guide as external files. The build uses the pinned CUDA 13.0 PyTorch runtime and works in CPU mode too. Rebuilding replaces `dist/MLPR`. Preserve any older release separately before rebuilding.

Distribute the entire `dist/MLPR` folder. Keep `MLPR.exe`, `_internal/`, `weights/best.pt`, `config.json`, and `README.txt` in their original relative locations.
