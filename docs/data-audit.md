# Data Preparation and Visual Findings

## Acquired author releases

- CRPD-multi: 1,585 images, split into 1,000 training, 250 validation, and 335 test images; 5,104 labeled plates.
- CRPD-double: 6,102 images, split into 4,000 training, 1,000 validation, and 1,102 test images.
- CCPD-Green: 11,776 images, split into 5,769 training, 1,001 validation, and 5,006 test images.
- CCPD2019: the complete 13.16 GB author archive has been downloaded and extracted. Per-source usable counts will be reported after screening.

Release file counts differ from some rounded publication counts. The converter uses actual files and the author-provided split membership.

## Visual inspection

An initial inspection rendered 18 whole scenes and 59 plate crops from CRPD-multi, including training, validation, and test samples. Additional contact sheets rendered 38 plate crops from 18 sampled CRPD-multi, CRPD-double, and CCPD-Green scenes with the ground-truth strings shown using a native-script font.

The samples established several concrete issues:

1. Visible plates are sometimes absent from CRPD full-scene annotations. These images cannot be treated as exhaustively labeled background.
2. CRPD mixes clockwise and counterclockwise polygon order. A complete scan found 176 reverse-winding plate annotations in CRPD-multi and 849 in CRPD-double. Most retain the same first corner; one multi-plate annotation also starts at a different polygon vertex.
3. Three CRPD-multi validation annotations contain coordinates and type but no transcription. They remain detection targets and do not receive OCR sequence loss.
4. Some labeled plates become too small for useful OCR after resizing, even when the original-image crop is readable. OCR masking records this model-resolution reason separately from blur or missing text.

The CRPD adapter preserves the cyclic polygon, repairs its winding, and rotates its starting vertex using the documented upright-road-scene policy. It does not independently sort x and y coordinates. CCPD uses the author's explicit BR, BL, TL, TR convention and is converted separately.

This is an AI visual spot check and structural scan, not a human certification of every transcription or exhaustive scene coverage. Image samples and identifying labels remain under ignored local audit directories.

## Automated screen

The mixed-data preparation tool checks decoding, label structure, finite and convex geometry, image bounds, plausible plate dimensions, text validity, contrast, severe blur/exposure, and plate size at the configured model resolution. Unknown text is masked rather than turned into a background object. An image with no usable OCR target can be excluded as a whole from the training pool; visible targets are never silently removed from a retained training image.

Official split membership is preserved. Exact training duplicates and exact matches to retained held-out images are excluded. This does not establish camera, vehicle, or near-duplicate independence.

The training pool must contain at least 30,000 retained images before readiness is declared. The complete source manifest counts, exclusions, corner repairs, and OCR masking reasons are written to `data/manifests/mixed/quality_report.json`.

## Supervision policy

Real scenes use positive-instance supervision and background supervision for unmatched duplicates on labeled plates. Unlabeled regions remain unknown. Known-complete procedural compositions made solely from labeled plate pixels provide ordinary background targets and zero-plate examples.

Evaluation uses real source images. Metrics against incomplete labels can penalize correct predictions on unlabeled plates; quality screening does not remove this limitation. Project validation/test are explicitly recorded stratified subsets of official source splits, and full structurally valid CRPD-multi evaluation splits are included.
