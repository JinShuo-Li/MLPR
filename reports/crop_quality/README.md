# OOD-Crop data quality audit

Source: [richjjj/chinese_license_plate_rec](https://huggingface.co/datasets/richjjj/chinese_license_plate_rec),
2025 root train/val LMDBs. Audit date: November 15, 2026. Neither upstream split
has been used for model weight updates. Labels and evaluation membership remain
unchanged.

## Full-file checks

| Check | Result |
| --- | ---: |
| Images / successful decodes | 12,590 / 12,590 |
| Unique byte hashes / decoded RGB images | 12,590 / 12,590 |
| Identical-pixel groups with conflicting labels | 0 |
| Seven-character / eight-character labels | 8,507 / 4,083 |
| Distinct source plate strings | 3,531 |
| Upstream train/val shared plate strings | 1,017 |
| Zhejiang images | 11,861 / 12,590 = 94.21% |
| Image height: minimum / median / maximum | 47 / 70 / 183 pixels |

Byte/pixel uniqueness does not establish near-duplicate or vehicle independence.
Repeated plate strings and similar views reduce effective diversity. If this
source is later used for training, split by identity instead of trusting the
upstream train/val division.

## Fresh visual review

A seeded selection contained 48 uniformly sampled crops, 24 additional
non-Zhejiang crops, and 24 sampled incorrect top-1 prediction cases. Two images
were selected in multiple strata: **94 distinct images** were inspected against
their source transcriptions, with **zero clear transcription errors observed**.
The failure-focused stratum is diagnostic and is not an unbiased estimate of
annotation error rate. This is one assistant's visual review, not exhaustive
certification of all 12,590 labels. An earlier separate stratified review of 107
images also reported visually consistent labels; overlap between reviews was
not quantified, so their counts must not be added as distinct audited images.

The inspected images contain blue/green plates, perspective, blur, reflection,
shadows, variable margins, and occasional tight edges. Many have small red
corner markers from upstream processing. Several identities recur across views.
These properties are acceptable for a crop OCR check but limit claims about
natural full-scene diversity. Private review sheets and selected image identifiers
remain in `data/audits/crop_quality_20261115/`, outside Git.

## Interpretation of 81.26%

The frozen phase-step-33,000 result is **759 correct full strings / 934 crops**.
It uses predicted regions and the highest-scoring accepted transcription, with
missing outputs counted as failures. The subset contains 650 distinct strings;
884/934 images (94.65%) are Zhejiang plates. Identity-macro accuracy is 82.62%.

The reviewed annotations support keeping this source as an external crop OCR
check. Strong geographic concentration and repeated identities prevent treating
81.26% as nationally balanced accuracy. Crop boundaries are not physical plate
corner ground truth, and there are no full-scene multi-plate annotations, so this
result does not establish detector or full-scene E2E performance. Source quality
looks usable in the inspected sample; broad coverage is its principal documented
limitation.

See [frozen measurements](../external_stage_sample_step33000/README.md) and
[aggregate audit](audit.json). No new inference, training, threshold tuning,
label correction, or TensorBoard write was performed for this audit.
