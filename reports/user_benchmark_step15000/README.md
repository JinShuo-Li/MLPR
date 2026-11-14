# Supplied 50-image benchmark: frozen step 15,000

All 50 supplied images were evaluated unchanged with the saved step-15,000 checkpoint. SHA256 hashes, image dimensions, and byte sizes match the supplied integrity manifest. Ground truth comes from the frozen CSV; filename geometry never overrides its text. No fine-tuning, threshold calibration, or image selection was performed.

## Target-text recognition

The primary result uses the highest-scoring accepted prediction, without using ground truth to select a candidate. These are full-image target-text results; the source does not certify exhaustive annotations for every visible plate.

| Category | Correct / images | Top-1 exact accuracy |
| --- | ---: | ---: |
| All | 33 / 50 | 66.00% |
| angle | 9 / 10 | 90.00% |
| blur | 7 / 10 | 70.00% |
| lighting | 5 / 10 | 50.00% |
| normal | 5 / 10 | 50.00% |
| small | 7 / 10 | 70.00% |

Character error rate is **7.26%**. Matching the target anywhere among accepted predictions is also **66.00%**, a secondary diagnostic. No image has zero accepted outputs; **11 images have multiple accepted outputs**. Exact text with exactly one accepted output is **54.00%**; this is an output-count diagnostic, not a certified full-scene success rate.

## Training overlap

**22 images have byte-identical copies in the training manifest.** In total, **23 target label strings occur in training** (including the byte-identical images). This supplied benchmark overlaps the original CCPD-based training data and is not an independent 50-image test.

| Group | Correct / images | Top-1 exact accuracy |
| --- | ---: | ---: |
| seen_training_image_bytes | 14 / 22 | 63.64% |
| seen_training_label | 15 / 23 | 65.22% |
| no_known_training_label_or_byte_overlap | 18 / 27 | 66.67% |

The groups above overlap: shared training labels include shared image bytes. The 27-image no-known-overlap group is disjoint from both. Exact-label and byte-hash checks do not certify vehicle or near-duplicate independence.

## Geometry and error inspection

Only **26 images** have official filename geometry. On those annotated targets, detection recall is **100.00%**, detection precision **96.30%**, and target-subset E2E F1 **60.38%**. These are not all-50 geometry metrics or an exhaustively annotated full-scene benchmark. No geometry metric is assigned to the other 24 images.

Of the **17** incorrect top-1 transcriptions, **10** differ only in the province character. The supplied contact sheet was visually inspected; original source CSV labels remain unchanged. No failed image was replaced.

## Reproduction and artifacts

```bash
python -m tools.evaluate_user_benchmark
```

Extract the supplied archive beneath `data/raw/user_benchmark/` first. The frozen protocol is `configs/inference_reviewed.json`: 512 x 896 and 768 x 1344, beam 3, zero crop margin, score threshold 0.5, image batch 1, regional batch 8, no NMS. This benchmark was not used to select these settings.

`metrics.json` contains aggregate results and checkpoint/input fingerprints. Local per-image GT/prediction comparisons and all predicted boxes are in `runs/user_benchmark_step15000/per_image.json` and `predictions.json`; original images and identifying predictions are excluded from Git. TensorBoard on port 6006 exposes the separate `user_benchmark_step15000/tensorboard` run.
