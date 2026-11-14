# Prediction Previews

These three annotated previews are included for the project README at the project owner's request. Each shows an actual full-image prediction on a manually reviewed project-validation image from [CRPD-multi](https://github.com/yxgong0/CRPD), using the step-7000 checkpoint and `ensemble_beam3_512_768` protocol.

The examples are deliberately selected successes. Each contains three readable plates and exactly three accepted predictions, with one-to-one box IoU at least 0.5 and exact complete transcriptions. They do not establish aggregate model performance or source-wide annotation completeness. Ground truth is used only to verify and select successful examples, never as inference input or drawn prediction geometry.

Colored rectangles show predicted boxes; dashed white outlines show predicted quadrilaterals. Lower panels show predicted-region crops and decoded annotation data. `predictions.json` records the predictions, source-image SHA256 values, and matched IoUs. Native plate symbols occur only as domain-required image or machine-readable prediction data; explanatory text is English.

Original source train/test membership is independent of this project's identity-grouped holdout assignment. All shown examples belong to custom validation. Full source images, remaining examples, full prediction dumps, and checkpoints remain local. Source dataset terms continue to apply.

Reproduce with `python tools/render_readme_examples.py` in the prepared local workspace. The renderer verifies full-scene success before exporting exactly three figures.
