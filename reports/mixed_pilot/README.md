# Mixed-Data Pilot Results

This report contains measured results from optimizer step 20000. It is an initial pilot, not a converged or production-quality benchmark.

## Dataset and quality

- Source images screened: 361,533.
- Retained training images after quality and exact-duplicate filtering: 252,154.
- Training plates: 259,854; OCR-eligible plates: 259,407.
- Project validation images: 1,358; project test images: 1,358.
- Split policy: Custom source-stratified approximately 80/10/10, grouped by plate identity and exact image content. Official source split membership remains in original_split.
- Original source membership remains recorded. Exact-image and plate-identity overlap across project splits is explicitly checked. Camera independence is not established.
- Project evaluation uses the documented stratified subsets of project holdouts, with all eligible CRPD-multi project holdouts included. It does not evaluate every held-out image or reproduce official source splits.
- Visual inspection found unannotated real plates. Real-scene training therefore uses positive and duplicate-only supervision; known-complete procedural compositions supply background supervision.
- Blurred cases are retained as requested. Contrast, sharpness, exposure, and resized plate dimensions are diagnostic only. Missing/placeholder transcriptions are masked for OCR, with their detection targets retained. The annotation screen does not certify every transcription as correct.

## Run

- Total parameters: 34,474,935; pretrained ViT parameters: 21,665,664.
- Hardware: NVIDIA GeForce RTX 4080 SUPER; PyTorch 2.8.0+cu128; CUDA 12.8.
- Physical batch size: 32; no gradient accumulation; image size: 512 by 896; BF16.
- ViT-Small/16, native detail features, 16 instance queries, six detection layers, four text layers.
- AdamW; head LR 0.0002; backbone LR 2e-05; first 200 steps freeze the ViT; GT-region probability reaches zero at step 4000.
- Formal training starts only after quality preparation creates the dataset readiness marker.
- Peak allocated CUDA memory: 22.67 GiB.
- Median steady-training throughput: 35.4 images/s (excludes periodic evaluation/checkpoint time).
- Threshold 0.80 was selected on full project validation and then fixed for test. No NMS is used.
- Enhanced inference uses predicted-region beam search and the explicit protocol recorded in validation_full.json; its input scales and confidence scoring differ from the training image size. Threshold calibration retains the configured detection-recall floor. Periodic baseline, single-scale, and multi-scale TensorBoard curves must not be joined.

## Results

| Metric | Validation | Test |
| --- | ---: | ---: |
| Detection AP50 | 97.13% | 97.47% |
| Detection AP50:95 | 80.84% | 82.17% |
| Detection precision | 90.05% | 91.39% |
| Detection recall | 97.18% | 98.10% |
| Detection F1 | 93.48% | 94.63% |
| E2E precision | 77.21% | 77.29% |
| E2E recall | 83.53% | 83.22% |
| E2E F1 | 80.24% | 80.15% |
| Localized OCR exact accuracy | 85.85% | 84.69% |
| Full-scene success | 71.94% | 72.68% |

Localized OCR accuracy is conditional on successful localization. E2E F1 additionally penalizes missed plates, wrong strings, and extra predictions.

| Test source | Images | AP50 | Detection recall | E2E F1 |
| --- | ---: | ---: | ---: | ---: |
| ccpd_base | 300 | 100.00% | 100.00% | 99.50% |
| ccpd_green | 300 | 99.98% | 99.33% | 95.65% |
| ccpd_robustness | 300 | 99.96% | 96.67% | 74.11% |
| crpd_double | 300 | 95.60% | 98.33% | 72.29% |
| crpd_multi | 158 | 95.13% | 96.81% | 72.98% |

![Training curves](training_curves.png)

![Test performance by source](test_by_source.png)

## Interpretation limits

The official real-scene labels are not exhaustive. Predictions on visible but unlabeled plates can be counted as false positives. Synthetic background transfer and the short pilot budget are additional limits. These numbers must not be presented as a directly comparable official CCPD single-target benchmark or evidence of deployment readiness.

Full numeric outputs and source counts are stored beside this report. Local checkpoints, predictions, original images, and visual audit samples remain outside Git under ignored directories. The inference checkpoint is `runs/mixed_pilot/inference.pt`; TensorBoard is served on port 6006.
