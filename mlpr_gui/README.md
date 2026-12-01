# MLPR desktop GUI

Use Windows x64 and Python 3.12. From the repository root, create a dedicated environment and install the runtime dependencies:

```powershell
py -3.12 -m venv .venv-mlpr
.\.venv-mlpr\Scripts\python.exe -m pip install -r .\mlpr_packaging\requirements-build.txt
```

Obtain the team-issued `best.pt` and save it as `weights/best.pt`. The GUI checks its SHA-256 against `config.json`. The weight file is distributed separately.

Double-click `Start_MLPR_GUI.bat`. Import or drop a local image and select **Start recognition**. Settings provides Auto, CPU, and CUDA. The selection is saved automatically. Auto uses compatible CUDA hardware when available and otherwise falls back to CPU.

The model loads and warms up in an independent process. If you start recognition during preparation, the current image is queued. The app reuses the model when you return to an already prepared device.

Use the toolbar or mouse wheel to zoom. Select a result or its detection outline to highlight the matching plate. Results show the rectified crop, text, color, character count, and score. Copy writes the recognized text to the clipboard. Save detection exports the original-sized image with overlays.

Keyboard shortcuts are Ctrl+O to import, Ctrl+Enter to recognize, and Ctrl+L to clear. Input or inference errors appear in the status bar. Reopen a valid image after an import error, or retry recognition after an inference process exits.

Close the app before changing settings directly in `config.json`. Weight paths are relative to the config file, and changes to the inference protocol take effect on restart. The defaults are 512×896 and 768×1344, Beam 3, a confidence threshold of 0.8, and Native Reading enabled.
