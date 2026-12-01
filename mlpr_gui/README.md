# MLPR desktop GUI

## Run from source

Use Windows x64. Python 3.12 is the tested version. Put the existing team-issued `best.pt` at `weights/best.pt` in the repository root. The GUI checks its SHA-256 against `config.json`.

If the MLPR model already runs in your environment, activate that environment and run these commands from the repository root:

```powershell
python -m pip install -r mlpr_gui/requirements-gui.txt
python -m mlpr_gui
```

For a dedicated environment, follow the [build environment setup](../mlpr_packaging/README.md). Double-click `Start_MLPR_GUI.bat` when using the local `.venv-mlpr` environment.

## Recognize plates

Import or drop a local image and select **Start recognition**. Use the toolbar or mouse wheel to zoom. Select a result or its detection outline to highlight the matching plate. Results show the rectified crop, text, color, character count, and score. Copy writes the recognized text to the clipboard. Save detection exports the original-sized image with overlays.

Color is estimated from the center of the rectified crop in HSV space. The app compares the support for blue, green, and yellow, then checks brightness and saturation for white or black when chromatic support is weak. Ambiguous crops are reported as unknown.

Keyboard shortcuts are Ctrl+O to import, Ctrl+Enter to recognize, and Ctrl+L to clear. Input or inference errors appear in the status bar. Reopen a valid image after an import error, or retry recognition after an inference process exits.

## Configure inference

Settings provides Auto, CPU, and CUDA. Auto selects CUDA if the installed PyTorch build and NVIDIA hardware support it, including native BF16. Otherwise it uses CPU. The app saves the device preference to `config.json`; in a source checkout, this changes the local copy of the tracked file.

The Qt window delegates model loading and inference to an independent process. By default, `preload` loads the model after the window opens and `warmup` exercises the two scales with a generated image. Warmup applies when preload is enabled. Recognition requested during preparation is queued, and switching back to a prepared device reuses its cached model.

Close the app before editing `config.json`. Weight paths are relative to the config file. The default protocol uses 512×896 and 768×1344, Beam 3, a confidence threshold of 0.8, and Native Reading.
