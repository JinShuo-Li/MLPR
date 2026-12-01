MLPR for Windows x64

Extract or copy the entire MLPR folder to a location you can write to.
Open MLPR.exe. Keep the accompanying files and folders next to it.
The app works offline and includes Python, PyTorch, and the CUDA runtime.

Import or drop an image and start recognition. If the model is still
preparing, the app processes the image as soon as the model is ready.
Settings provides Auto, CPU, and CUDA and saves the choice to config.json.
Auto falls back to CPU when compatible CUDA is unavailable. GPU acceleration
requires an NVIDIA driver compatible with CUDA 13.0 and native BF16 support.

Select a plate or its outline to highlight the corresponding result. Copy a
plate number from its result or save an image with the detection overlay.

Close the app before editing config.json. Weight paths are relative to the
config file. Update weights_sha256 if using a different compatible checkpoint.
The warmup option applies when preload is enabled.
