# Evaluation and Experiments

## Separate localization, OCR, and end-to-end behavior

Report:

- Detection precision, recall, AP50, and AP across IoU thresholds.
- Optional quadrilateral overlap and normalized corner error where true corners exist.
- Exact full-string accuracy and character error rate on readable GT regions.
- Exact full-string accuracy on jittered GT regions.
- End-to-end precision/recall/F1 requiring a spatial match and exact readable transcription.
- Detection recall on unreadable plates.
- Count error and full-scene success: all eligible readable plates correctly localized/transcribed with no extra in-scope predictions.
- Latency, peak memory, image resolution, hardware, batch size, and whether OCR is included.

For end-to-end evaluation, pair predictions to GT using a one-to-one protocol with a declared geometry threshold, initially IoU >= 0.5 for axis-aligned boxes. Count repeated predictions as false positives. Report a stricter geometry threshold as a secondary result. Do not accept correct text from an unrelated region.

Unreadable instances participate in detection metrics but do not require exact transcription. Match unreadable/localized GT before ignoring residual predictions under the declared evaluator rules. Missing text must not automatically make a real plate a false positive.

Preserve official benchmark metrics separately where they differ, including CCPD's single-target convention. Threshold selection uses validation data only.

## Stratification

Break out zero, one, two, three-to-four, and five-or-more plate images, and explicitly report any images beyond 16-instance capacity. Also report performance by post-resize plate height/width, layout, readable versus unreadable, night/day, source, and camera split.

Small-plate recall must use post-resize sizes as well as original sizes. A scene with many plates is not necessarily hard for matching if every plate is large.

## Collapse measurements

Measure duplicates before optional NMS. Define a duplicate diagnostic as multiple confident predictions overlapping the same GT above a fixed IoU threshold; the main evaluation still uses one-to-one matching.

Track per-query utilization without requiring a uniform distribution. Plot recall versus actual plate count alongside confidence/count distributions. A model with uneven query utilization and strong crowded recall is not automatically collapsed.

## Initial comparison matrix

| Experiment | Change | Question |
| --- | --- | --- |
| E0 | Detector plus GT-region OCR control | Are labels and text features learnable? |
| E1 | Plain ViT/16, 16 queries, geometry matching, predicted regions | Minimal complete baseline |
| E2 | Add genuine high-resolution adapter features | Is spatial detail limiting? |
| E3 | Add deformable attention if absent in E1 implementation | Does localized multi-scale attention help? |
| E4 | Add denoising with isolation masks | Does assignment become easier to optimize? |
| E5 | Compare 8, 16, and 32 queries | Is 16 sufficient for capacity and optimization? |
| E6 | Compare geometry-only and late text-aware matching | Does text resolve spatial ambiguity? |
| E7 | Remove real multi-plate training, preserving budget | Does single-target training explain crowded failure? |
| E8 | GT-only versus jittered/predicted-region curriculum | Is train/inference crop mismatch limiting? |
| E9 | Test coordinate gradients from OCR | Does joint geometry optimization help or destabilize? |
| E10 | Real-only versus added synthetic multi-plate scenes | Does composition improve real crowded recall? |

Keep initialization, image resolution, data splits, image exposures, and budget controlled where feasible. E1 can use deformable attention from the outset; if so, label E3 as a dense-attention comparison rather than presenting it as a newly added component.

## Acceptance criteria before a larger run

- The verified tiny dataset can be overfit, including multi-instance scenes.
- GT permutation does not materially change set loss.
- Instance text never becomes detached from its matched box/corners.
- Unreadable and ignored targets follow documented masks.
- Zero-object and zero-readable-text batches produce finite losses.
- GT counts above query capacity never disappear silently.
- Validation uses predicted geometry and contains audited real multi-plate images.
- No data leakage, GT-conditioned inference input, or denoising token leakage is found.

Set numeric production targets only after collecting the target-domain validation set and deployment requirements. This proposal does not claim an expected accuracy or FPS.
