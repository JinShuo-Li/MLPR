# Inference Protocol and Success Metrics

## Original baseline

The evaluator preserves aspect ratio inside a 512 by 896 canvas with bottom/right padding. Sixteen queries predict plate geometry and foreground scores. OCR uses predicted quadrilaterals and greedy autoregressive decoding, with a maximum of 16 characters and EOS termination. PAD, BOS, and UNK cannot be emitted. There is no beam search, plate-format constraint, NMS, top-k count selection, or test-time augmentation.

Queries with detection score at least 0.05 are decoded. Final acceptance uses the detection score alone; recorded text confidence does not affect acceptance. Validation searches detection thresholds from 0.10 through 0.90 in increments of 0.05, maximizing E2E F1 and breaking ties with detection F1. Periodic validation therefore measures a validation-tuned operating point, not a frozen deployment threshold. Final evaluation calibrates on validation and fixes that threshold for test.

Matching uses axis-aligned bounding-box IoU at least 0.5, maximizing eligible match cardinality before IoU. It does not match by transcription, and each prediction and target can participate in at most one match. Correct text on a badly localized query does not count as E2E success.

## Metric definitions

Let C be correctly localized plates with exactly correct full transcriptions, G the number of readable ground-truth plates, L the readable plates successfully localized, and P the accepted predictions after subtracting predictions matched to OCR-masked ground truth.

| Metric | Definition | Main failure modes counted |
| --- | --- | --- |
| E2E precision | C / P | Wrong strings, extra predictions, duplicates, failed localization |
| E2E recall | C / G | Missed plates, failed localization, any transcription error |
| E2E F1 | 2C / (P + G) | Both precision and recall failures |
| Localized OCR exact accuracy | C / L | Transcription errors among localized readable plates |
| Localized OCR CER | Sum of edit distances / localized GT character count | Character-level errors among localized readable plates; lower is better |
| Full-scene success | Successful images / all images | Any missed plate, extra query, localization failure, or readable transcription error in an image |

One incorrect character makes a plate fail exact-match metrics. OCR-masked plates still require detection for full-scene success, but their text is not scored. Metrics aggregate plate counts across images except full-scene success, which weights each image equally. Consequently scene success is not mathematically required to be below E2E F1. GT-region OCR is an explicitly separate diagnostic and is not full-image E2E performance.

At the unchanged step-4000 checkpoint on the reviewed pool, C=63, G=132, L=131, P=166. Thus E2E precision is 37.95%, E2E recall is 47.73%, E2E F1 is 42.28%, and localized OCR exact accuracy is 48.09%. Scene success is 51/105 = 48.57%. Detection matches 137/138 plates, while 172 queries pass the selected 0.90 threshold. Detection recall is already high; exact OCR and extra predictions remain substantial limitations. Counted duplicates are zero at this operating point, so NMS is a lower-priority hypothesis.

## Proposed controlled comparisons

These are proposed experiments, not implemented improvements or measured gains. Compare the same fixed checkpoint on the same reviewed pool, select settings on validation only, and retain the original baseline. Report E2E precision/recall/F1, scene success by plate count, per-source results, latency, and coverage. Use an independent holdout for final protocol selection claims; repeatedly tuning on this small reviewed pool risks overfitting.

1. Extend the threshold sweep above 0.90, including 0.95, 0.98, 0.99, and 0.995, because the current optimum touches the search boundary. Also compare one fixed threshold across checkpoints so recalibration is distinguishable from learning. This can be scored from cached predictions without another forward pass.
2. Compare detection-only acceptance with calibrated detection/text-confidence acceptance. Text confidence is a length-normalized geometric mean including EOS, not a calibrated probability that the full plate is correct. Rejecting uncertain OCR may improve precision while reducing recall; report both and the acceptance rate.
3. Compare greedy decoding with a small beam and optional explicit plate-format constraints. Declare covered plate types and exceptions. Seven/eight-character assumptions are not valid for every plate category. Constraints must never use GT text or a validation plate lexicon. Measure exact-string accuracy and latency; do not assume beam search improves either.
4. Inspect predicted quadrilateral quality versus an axis-aligned crop and small crop-margin alternatives. Keep matching geometry and OCR extraction changes explicit. GT crops may diagnose a recognition ceiling but cannot replace predicted crops in E2E evaluation.
5. Test duplicate suppression only if duplicate errors become material. Spatial suppression can incorrectly merge nearby distinct plates. Never use top-1 inference for a multi-plate benchmark or use GT plate count to choose queries.
6. Consider higher-resolution or multi-scale inference after cheaper protocol changes. The backbone's token count, latency, and memory increase, and training shares the GPU. Do not interrupt the active 20k-step run for speculative sweeps.

Keep separate protocol identifiers and manifest hashes for all comparisons. The original 95-image pool and reviewed 105-image pool have different annotation completeness, source composition, and OCR eligibility; their score difference is not a controlled inference-protocol gain.

## Implemented enhanced protocol

The resource-bounded comparison and its selected protocol are now implemented. See [measured comparisons](../reports/inference_protocol/README.md). `configs/inference_reviewed.json` selects two original-image input scales, 512 by 896 and 768 by 1344, with beam width 3. Predicted boxes are associated across scales by one-to-one IoU matching at 0.5, without GT correspondence. Each association selects the transcription with higher length-normalized OCR confidence and the maximum detection score. Unmatched detections remain candidates. Final score is detection score times OCR confidence, accepted at 0.5. This is explicit cross-scale association, not a claim of learned query correspondence across scales.

The selected setting preserves at least 97% validation detection recall during protocol calibration and must not reduce calibration-pool scene success relative to the baseline. These selection conditions do not guarantee recall on future data. Fixed parameters selected at step 4000 are used for subsequent checkpoint comparisons. The final validation/test workflow also consumes the saved protocol, recalibrates its threshold on validation with the recall floor, and exports that threshold with the protocol. The test set has not been used for this selection.

The watcher logs `validation_inference_control/` and `validation_multiscale_fixed/` without restarting or changing the active batch-32 training process. Periodic `validation_reviewed/` remains the original in-process inference protocol. A 12% CUDA allocator limit bounds the separate inference process; actual reserved allocation is reported alongside evaluation latency. Time measurements made during concurrent training are not isolated deployment latency benchmarks. Combined-score AP ranks by detection times OCR confidence and must not be described as pure detection-head AP.

Explicit evaluation example:

```bash
python -m lpr.evaluate --checkpoint runs/mixed_pilot/last.pt \
  --manifest data/manifests/project80/val_reviewed.jsonl \
  --protocol configs/inference_reviewed.json --output runs/manual_enhanced.json
```

## Optional duplicate suppression

`--dedup-iou` applies greedy post-fusion suppression to accepted predictions: among predicted boxes with IoU at or above the threshold, the highest combined score survives. Duplicates are associated by predicted boxes only. The option is disabled by default, so the frozen `configs/inference_reviewed.json` results are unchanged; a protocol JSON may also set `dedup_iou`.

Measured on a 50-image convenience sample on 2026-11-30 (34 deterministically sampled CRPD-multi official-test images with readable 1-4-plate annotations, plus 16 in-repository assets), IoU 0.5 removed two duplicate boxes in two images. CRPD-multi E2E F1 changed from 88.52% to 89.26%, full-scene success from 61.76% to 64.71%, counted duplicates from 1 to 0, and detection recall stayed at 100%. Across all 50 images, text-level full-scene success changed from 72% to 74%. The sample contains only two duplicate pairs, CRPD-multi is part of the training mixture, and the 16 in-repository assets are not independent. These numbers are a smoke test, not a general effect estimate.

On the same sample, requiring cross-scale votes or raising acceptance to 0.90 changed results more, but those are separate protocol decisions and remain unvalidated. Spatial suppression can merge nearby distinct plates; validate any threshold on independent scenes before adopting it as a default.
