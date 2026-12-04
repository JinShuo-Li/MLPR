# MLPR desktop GUI

## Run from source

Put the existing team-issued `best.pt` at `weights/best.pt` in the repository root. The GUI checks its SHA-256 against `config.json`. Reuse a working MLPR environment with Python 3.11 or newer (Python 3.12 was used for Windows verification).

### Windows

Double-click `Start_MLPR_GUI.bat`. The script uses the active virtual or Conda environment, a local `.venv-mlpr`, a registered Conda environment named `lpr`, or Python on PATH, in that order. It checks that the model dependencies are present and installs PySide6 Essentials only if Qt is missing. The installer targets the selected environment and does not install or upgrade PyTorch or CUDA.

If the script cannot find your environment, activate your existing model environment and run `Start_MLPR_GUI.bat` from that terminal. To select a particular interpreter explicitly, set `MLPR_PYTHON` to its full `python.exe` path. For a new dedicated environment, see the [build environment setup](../mlpr_packaging/README.md).

### Linux and macOS

Activate the environment in which the MLPR model already runs. From the repository root, run:

```sh
python -m mlpr_gui.launch
```

The launcher checks the existing model dependencies and installs PySide6 Essentials only if Qt is missing. You need compatible Python and model libraries for your OS and architecture, plus a graphical desktop. Linux also needs the system libraries for the active Qt display backend (X11 or Wayland). The [PySide6 wheel list](https://pypi.org/project/PySide6-Essentials/6.10.2/#files) lists the OS and architecture requirements for the pinned version.

### Devices and verification

| Platform | Device selection | Verification |
| --- | --- | --- |
| Windows x64 | CPU or compatible NVIDIA CUDA; Auto falls back to CPU. | CPU and CUDA inference previously verified; process startup and shutdown checked after the platform changes. |
| Linux | CPU or compatible NVIDIA CUDA is selected by the same probe. | Worker startup, config paths, pipes, and shutdown checked under Ubuntu WSL with stubbed model dependencies. Qt desktop and inference still need native verification. |
| macOS | CPU; Auto resolves to CPU. The app has no MPS path. | Source inspection only. |

CUDA requires a compatible PyTorch build, NVIDIA driver, and GPU with native BF16 support. The portable package and EXE build are Windows-only. See the [Windows release guide](../mlpr_packaging/README.md) for building and for running an already packaged copy.

## Recognize plates

Import or drop a local image and select **Start recognition**. Use the toolbar or mouse wheel to zoom. Select a result or its detection outline to highlight the matching plate. Results show the rectified crop, text, color, character count, and score. Copy writes the recognized text to the clipboard. Save detection exports the original-sized image with overlays.

Color is estimated from the center of the rectified crop in HSV space. The app compares the support for blue, green, and yellow, then checks brightness and saturation for white or black when chromatic support is weak. Ambiguous crops are reported as unknown.

Keyboard shortcuts are Ctrl+O to import, Ctrl+Enter to recognize, and Ctrl+L to clear. Input or inference errors appear in the status bar. Reopen a valid image after an import error, or retry recognition after an inference process exits.

### Image formats

The GUI accepts JPEG/JFIF, MPO, PNG, BMP/DIB, WebP, TIFF, GIF, JPEG 2000, PBM/PGM/PPM/PNM, and ICO. AVIF (`.avif`) is enabled when the installed Pillow build provides the decoder. Both the extension and detected encoding must be supported.

The app processes a single frame per file. MPO and JPEG files with an MPF index use the primary image; auxiliary images and HDR gain maps are ignored. AVIF sequences use the first frame. The GUI applies EXIF orientation and composites transparency over white before preview and recognition.

The import status distinguishes unsupported extensions, unsupported encodings, decode failures, oversized files, and excessive image dimensions. The limits are 64 MiB per file, 40 million pixels, and 32,766 pixels per side.

## Configure inference

Settings provides Auto, CPU, and CUDA. Auto selects CUDA if the installed PyTorch build and NVIDIA hardware support it, including native BF16. Otherwise it uses CPU. The app saves the device preference to `config.json`; in a source checkout, this changes the local copy of the tracked file.

The Qt window delegates model loading and inference to an independent process. By default, `preload` loads the model after the window opens and `warmup` exercises the two scales with a generated image. Warmup applies when preload is enabled. Recognition requested during preparation is queued, and switching back to a prepared device reuses its cached model.

Close the app before editing `config.json`. Weight paths are relative to the config file. The default protocol uses 512×896 and 768×1344, Beam 3, a confidence threshold of 0.8, and Native Reading.
