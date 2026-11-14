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

## Complete LSV-LP author sample

| Sequence | Frames | Detection recall | E2E F1 | Entire scene correct |
| --- | ---: | ---: | ---: | ---: |
| All sample frames | 900 | 93.32% | 19.09% | 17.00% |
| move2move/137 | 300 | 86.20% | 13.48% | 3.67% |
| move2static/168 | 300 | 96.69% | 20.00% | 47.33% |
| static2move/336 | 300 | 96.15% | 22.64% | 0.00% |

This is all **900 frames of the downloaded author sample**, not the complete
LSV-LP dataset. There are 1,212 annotated plates and
1,187 readable targets. The 25 source-unreadable targets
remain in detection evaluation. All 198 readable targets containing unsupported
`I` remain in the primary exact-text denominator. Partial-plate omissions were
observed during manual inspection, so annotation completeness is not certified.

A separate `I` to `1` target sensitivity analysis changes 198 targets and
produces E2E F1 **20.88%** and full-scene success
**17.00%**. It is a label-format
diagnostic, not a replacement primary score or a fully reviewed correction set.

Empty and nonempty scenes differ substantially: 189
empty frames have 57.14%
correct no-output decisions; 711 nonempty frames
have **6.33%** full-scene
success. Detection precision is **45.29%**, with
2,497 accepted predictions against 1,212
source targets. Conditional OCR exact accuracy on localized readable plates is
**31.20%**. Duplicate predictions number
5; duplicates alone cannot explain the extra outputs.

## Artifacts and limits

JSON files contain complete aggregate metrics, partition/sequence breakdowns,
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

## Error inspection and next priorities

Among 1,125 localized readable source targets,
351 are exact; 251 errors affect only
the province character, 124 preserve the province but
change the remaining string, and 399 affect both.
These counts use original labels, including their known errors.

Manual inspection of 6 prediction
scenes found false detections on a bottle crate, taxi roof sign, roadside sign,
and reflective-vest text, alongside province-character substitutions. Some
predicted partial plates also lack source labels. None of the accepted prediction
centers lies in model-input padding. This is sampled error attribution, not a
manual classification of every unmatched prediction.

Before fine-tuning, prioritize independently reviewed full-scene validation,
identity/sequence separation, province coverage, and real annotated background
negatives. OCR-only cropped data cannot establish full-scene annotation coverage
or directly supervise missing background regions. Preserve the frozen results
when comparing any subsequent adaptation. No fine-tuning has started.
