# Architecture illustration assets

These files correspond to the three predicted plates shown top-to-bottom in the architecture diagram.

| File | Resolution (width x height) | Meaning |
| --- | --- | --- |
| source_scene.jpg | 1920 x 1080 | Byte-identical original scene |
| predicted_scene.png | 1920 x 1080 | Full-resolution scene with predicted boxes |
| plate_01_source.png | 83 x 31 | Exact source pixels: SC-A8NA06 |
| plate_01_model.png | 256 x 64 | Rectified model input: SC-A8NA06 |
| plate_02_source.png | 124 x 43 | Exact source pixels: SC-A7M7C7 |
| plate_02_model.png | 256 x 64 | Rectified model input: SC-A7M7C7 |
| plate_03_source.png | 121 x 39 | Exact source pixels: JS-EQ659F |
| plate_03_model.png | 256 x 64 | Rectified model input: JS-EQ659F |
| plate_stack.png | 256 x 192 | Three model inputs stacked in figure order |

The source crops are exact RGB slices with no resizing, warping, or interpolation.
The model crops use predicted quadrilaterals and projective rectification, as in
the model; their dimensions are network input dimensions, not original resolution.
The manifest records source coordinates, dimensions, and SHA-256 checksums.
The PDF preserves the original scene and model crop pixel arrays alongside vector
labels, modules, and arrows.
