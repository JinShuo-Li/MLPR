# Random ID test evaluation at phase step 33,000

Uniform sampling without replacement selected 1,000 images from the complete
31,518-image same-source project test pool, sorted by image ID, using seed
20261115. Selection was frozen before inference, without outcome or difficulty
filtering. This is a new random subset of the full pool, not the older
1,358-image source-stratified test subset.

The exact frozen native-ROI checkpoint used for the earlier OOD-Crop evaluation
was reused. Inference uses two scales (512 x 896 and 768 x 1344), beam 3,
threshold 0.8, image batch 1, regional batch 8, and predicted geometry only.
No weights or thresholds were updated and no TensorBoard events were written.
Training continued independently. Elapsed shared-machine inference and scoring:
206.8 seconds.

| Metric | Result |
| --- | ---: |
| Images / annotated readable plates | 1,000 / 1,019 |
| Detection precision / recall | 98.07% / 99.51% |
| AP50 / AP50:95 | 98.54% / 91.74% |
| E2E precision / recall | 94.10% / 95.49% |
| E2E F1 | **94.79%** |
| Localized OCR exact accuracy | **973/1,014 = 95.96%** |
| Localized OCR CER | 0.70% |
| Complete-scene success | **938/1,000 = 93.80%** |
| Accepted predictions / duplicate predictions | 1,034 / 14 |

E2E requires a one-to-one IoU >= 0.5 match and an exact full transcription.
Localized OCR uses only localized readable targets and excludes missed plates;
E2E recall includes those misses. Complete-scene success also requires no extra
outputs. Neither E2E F1 nor localized OCR is the same metric as top-ranked
provided-crop FAcc in the OOD-Crop report.

## Source breakdown

| Source | Images | Localized OCR exact | E2E F1 | Complete-scene success |
| --- | ---: | ---: | ---: | ---: |
| ccpd_base | 624 | 100.00% | 99.36% | 98.72% |
| ccpd_robustness | 316 | 88.10% | 86.30% | 85.44% |
| ccpd_green | 45 | 97.78% | 96.70% | 95.56% |
| crpd_double | 11 | 90.91% | 86.96% | 63.64% |
| crpd_multi | 4 | 91.67% | 88.00% | 50.00% |

The sample contains 985 single-target, 11 two-target, and four three-target
images under source annotations. Minority-source samples are small; their
percentages have limited precision. Most observed OCR errors occur in the
robustness source, while all 624 localized base-source targets are read exactly.

## Isolation and annotation limits

All 1,000 sampled images passed source-byte-hash, decoding, and dimension checks.
There are zero known exact training-image byte-hash overlaps and zero readable
training plate-string overlaps. The sample contains 999 distinct readable strings.
These checks do not certify camera, vehicle, pretraining, or near-duplicate
independence. This is same-source (ID) evaluation, not an external-domain test.

All source records declare partial or target-only coverage. Source annotations
are not manually certified exhaustive or error-free; legitimate unannotated
plates can be counted as extra outputs. Scores are against the supplied
annotations, not a newly reviewed complete-scene gold set.

The private artifact directory in `receipt.json` contains the frozen selection,
configuration, predictions for each scale and fusion, and immutable model snapshot.
Raw images, plate strings, and per-image predictions remain outside Git.

```bash
python -m tools.evaluate_id_sample \
  --checkpoint data/audits/external_sample_1000_seed20261115_step033000_20261115_021850/model_snapshot.pt \
  --count 1000 --seed 20261115
```
