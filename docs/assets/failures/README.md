# Failure Previews

Three selected unsuccessful project-validation predictions are included for the README at the project owner's request. They use the same step-7000 checkpoint and fixed `ensemble_beam3_512_768` settings as the successful previews.

| Case | Source | GT plates | Accepted predictions | Exact matched strings | Failure |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | CRPD-multi | 3 | 3 | 2 | Wrong province character in a night scene |
| 2 | CRPD-multi | 4 | 5 | 4 | Two queries duplicate the same physical plate |
| 3 | CCPD blur | 1 | 1 | 0 | G-to-0 confusion in a blurred plate |

Every GT plate in these cases has a one-to-one predicted-box match at IoU at least 0.5. All three images fail full-scene success. Case 2 still has perfect readable-plate E2E recall but loses E2E precision because the duplicate is an extra prediction. GT is used only for error attribution after inference; rendered geometry and OCR outputs come from predictions.

Green rectangles show correctly read predictions, red rectangles show OCR errors, amber rectangles show extra detections, and dashed white outlines show predicted quadrilaterals. Right-hand panels show predicted-region crops and separate predicted/GT strings. A duplicate has no additional GT instance to match, even if its transcription agrees with an existing plate. `predictions.json` records source hashes, geometry, confidence, query indices, matched IoUs, and status labels. Native plate characters occur only as domain-required image or machine-readable comparison data; explanatory prose is English.

Source images are from [CRPD](https://github.com/yxgong0/CRPD) and [CCPD](https://github.com/detectRecog/CCPD). All examples belong to the project's custom validation partition; original source split names do not define project membership. These selected examples do not estimate error rates, certify source-wide annotation completeness, or replace the aggregate evaluation. Source dataset terms continue to apply.

Reproduce with `python tools/render_readme_failures.py` using local data and the saved step-7000 predictions. The renderer verifies the matching and expected error counts before exporting exactly three figures.
