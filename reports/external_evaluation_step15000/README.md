# Frozen step-15,000 external evaluation

No fine-tuning or external threshold selection preceded these results. Inference
uses the saved two-scale beam-3 protocol at threshold 0.5, with predicted regions.
See [dataset scope, annotation audit, and reproduction](../../docs/external_evaluation.md).

## Complete acquired crop set

| Partition | Images | Top-1 exact text | Exact text with exactly one output |
| --- | ---: | ---: | ---: |
| All acquired crops | 12,590 | 0.00% | 0.00% |
| Upstream train | 10,701 | 0.00% | 0.00% |
| Upstream val | 1,889 | 0.00% | 0.00% |

Image accuracy includes missing outputs as failures. Identity-macro accuracy is
**0.00%**, province-macro accuracy
**0.00%**, and character error rate
**90.81%**. There are
318 images with no accepted prediction and
10,594 with multiple accepted predictions.

These are provided-crop recognition results, not full-scene detection or E2E
metrics. All 12,590 acquired images are included. The upstream partitions share
1,017 label strings and the source is
94.2% Zhejiang images; repeated labels and frames reduce effective diversity.
Neither partition was used to train these weights.

## Artifacts and limits

JSON files contain complete aggregate metrics, partition breakdowns,
manifest and checkpoint fingerprints, and resource settings. Images and
per-image predictions remain local. Image batching was reduced after an
allocator-cap failure; the completed first scale was reused. Recorded crop
elapsed time therefore excludes that reused scale and is not an inference
benchmark. Training ran concurrently.

The existing reviewed 105-image pool served protocol selection and monitoring;
later inspection found transcription errors and a mislabeled identity shared
with training. Its historical scores are not a clean independent benchmark and
should not be compared directly with these new source distributions.

## Exploratory provided-region crop diagnostic

All 12,590 crops were also evaluated with their input extent
provided to the regional OCR head: fit within 192 x 96 while preserving aspect
ratio, center on a mean-color 512 x 896 canvas, zero instance condition, beam 3,
and no confidence rejection. Exact text accuracy is
**33.65%**, identity-macro accuracy
**32.62%**, province-macro
accuracy **41.24%**, and CER
**19.62%**.

This changes scale/context and bypasses predicted localization and query
conditioning. It is **not E2E**. The protocol was chosen after seeing the original
pipeline failure and an eight-image smoke test, so it is an exploratory diagnostic,
not an untouched benchmark or a replacement for the original 0% pipeline result.
No image filtering or weight update was performed.
