# Independent validation v1

The frozen package contains **228 unique full-scene images**, manually inspected before running the model. It replaces the old monitoring pool as the reference for subsequent recognition comparisons. It is a curated diagnostic validation set, not an official benchmark or a statistically representative deployment sample.

| Partition | Images | Plates | Readable | Purpose |
| --- | ---: | ---: | ---: | --- |
| Strict core | 173 | 177 | 177 | Primary detection, exact-string E2E, and complete-scene metrics |
| Detection supplement | 34 | 61 | 29 | Difficult scenes, including 32 confirmed unreadable plates |
| Same-source green control | 21 | 21 | 19 | Small electric-vehicle control; reported separately |
| LPDS combined: core + supplement | 207 | 238 | 206 | External-source full-scene detection diagnostic |

The combined row overlaps the first two rows. The strict core covers **all 31 province abbreviations**, includes four multi-plate scenes and one genuinely empty scene. The combined LPDS set includes 23 multi-plate scenes. The green control covers five provinces and is too small for a standalone robustness claim. See [complete counts](statistics.json) and the [freeze receipt](freeze_receipt.json).

## Source selection and visual audit

The external source is [License-plate-data-set](https://github.com/treeandgrass/License-plate-data-set), acquired locally as an archive with 1,223 JPEG files. Initial sampling used deterministic province quotas from source metadata, followed by visual correction of the actual province and transcript. Further candidates filled thin province coverage. All **241 selected external candidates** received individual full-scene inspection; all accepted scenes also received enlarged plate inspection. Thirty previously unused CCPD-green validation candidates received full-scene and enlarged-plate inspection; nine were conservatively quarantined by the training-image perceptual-similarity buffer, leaving 21.

The reviewer was a **single assistant performing visual inspection**, not two independent human annotators. Source filenames were checked against pixels and corrected where wrong. Classical color masks proposed some boxes; the reviewer checked and corrected their geometry. No OCR model, model predictions, model confidence, or success/failure scores were used to select or relabel this collection. No automatic blur exclusion was applied.

The audit distinguished four outcomes:

- A confirmed physical plate with a fully verifiable string receives detection and transcription labels.
- A confirmed physical plate with any unverifiable character receives a detection label and `text_valid=false`; its source filename is never substituted as truth.
- An ambiguous possible plate or unresolved distant vehicle region receives an explicit ignore region.
- Confirmed background text or a vehicle-body marking remains background and receives no plate label or ignore exemption.

The strict core has **no unreadable objects and no ignore regions**. The detection supplement contains 26 ignore regions in 16 scenes; the green control contains four ignore regions in four scenes. Accepted full scenes were checked for additional visible plates, including background vehicles. Coverage means *reviewed visible plates outside explicit ignore regions*, not a promise of perfect exhaustive annotation. Collages, unresolvable dense scenes, source-provided tight crops, direct location-cue overlays, duplicate identities/images, and conservative training-identity neighbors were quarantined. Four readable targets contain `O`, unsupported by the current model vocabulary; they remain valid targets and are not excluded to improve scores.

LPDS geometry is a manually checked **axis-aligned box**, stored as rectangle corners with `quad_valid=false`; it is not verified four-corner or rectification ground truth. The green control retains source quadrilaterals after visual inspection. Do not report LPDS corner accuracy or GT-region OCR as E2E performance.

## Isolation and freeze

Every accepted image was checked against **252,154 baseline training images** using raw-byte SHA-256, decoded BGR pixel SHA-256, and verified readable identities. A conservative identity buffer excludes edit distance zero **or one**, including secondary objects, to catch source transcription variants. There were **zero remaining conflicts**, zero cross-image readable-identity duplicates, and zero corrected-readable-identity overlap with the supplied 50-image user benchmark. Repeated text on two distinct physical plates within one scene is allowed.

All training images were indexed with 64-bit pHash and dHash. Candidate matches at pHash distance <= 8 or dHash distance <= 6 were flagged. Eight external candidate/training pairs were individually compared and found to depict different vehicles/views; their review decisions remain in the private audit ledger. The green control uses a stricter conservative exclusion of every flagged candidate. Perceptual thresholds are screening heuristics, not mathematical proof that all near-duplicates have been found.

The **entire 1,223-image LPDS archive** is reserved from future training, including unselected/quarantined images, to reduce source and sequence leakage. Selected green images and all known validation identities are reserved as well. A few known capture families have `capture_group` metadata; different frames in one family must not be treated as independent statistical samples. Unknown capture provenance, pretraining membership, and unreadable plate identities cannot be certified. The headline core has verified readable identities; the supplement's unreadable identities have no identity-independence claim. CCPD-green remains a **same-source** control, not evidence of external-domain generalization.

Local frozen artifacts live in `data/validation/independent_v1/`:

- `val_core.jsonl`, `val_detection_supplement.jsonl`, `val_all.jsonl`, `val_green_control.jsonl`.
- `images/`: anonymous filenames, original image bytes unchanged.
- `provenance.json`: source records, individual annotations, review decisions, and image-isolation evidence.
- `reserved_source_hashes.json`, `statistics.json`, `FROZEN.json`: reservation list and cryptographic integrity receipt.

The complete candidate/quarantine ledger and training fingerprints remain in `data/audits/independent_validation_v1/`. Raw images, transcripts, identifying examples, and model predictions stay outside Git. A repository clone alone does not contain the dataset. The Git receipt contains the exact manifest/provenance hashes, preventing a silent later relabeling. Corrections require a new version with a documented diff; v1 must remain unchanged.

## Reproduction and scoring

From the configured `lpr` environment, validate a proposed future training manifest before any training:

```bash
python -m tools.validation_isolation \
  --training-manifest data/manifests/project80/train.jsonl
```

This guard verifies frozen manifests/images and rejects reserved raw bytes and readable identities within one edit. It does not automatically run perceptual matching on newly acquired training inputs; those need an additional image audit. Do not point a training configuration at these validation manifests. The full held-out archive must remain excluded even when a selected plate's identity is unreadable.

The curator can create a **new destination only**, from the retained signed-off audit inputs:

```bash
python -m tools.freeze_independent_validation --output data/validation/reproduced_v1
```

For a fixed-weight evaluation:

```bash
python -m tools.evaluate_independent_validation \
  --checkpoint runs/mixed_pilot/inference.pt \
  --output runs/independent_validation_v1_step20000
```

The evaluator verifies the freeze, uses the existing two-scale beam-3 predicted-region protocol, and scores the historically chosen **0.5 and 0.8** operating thresholds without a sweep or recalibration. Ignore regions exclude predictions with intersection/prediction-area >= 0.5, except that every prediction overlapping any regular GT at IoU >= 0.5 remains scored, including duplicates. The mask uses the loader's exact rounded letterbox transform at the reference scale. Raw and scored predictions are saved separately. Detection includes unreadable GT; E2E uses readable GT, and complete-scene success still requires unreadable targets to be detected. Use the strict core as the primary exact-string result; do not pool the green control into the external headline.

The current AP metrics rank the pipeline's joint detection/OCR scores, so they are protocol AP rather than a detector-only ranking. Axis-aligned annotation limits tight-IoU interpretation, especially AP50:95. The core has few multi-plate scenes and only one negative, while rare province and green strata have small denominators. Report counts with percentages and compare the same frozen membership; do not infer fleet-wide accuracy from this set. Keep a separate future test collection for a final claim after fine-tuning or extensive validation-driven decisions.

## Verification

The initial freeze passed all-image decoding and loader correspondence checks, the baseline training isolation guard, and **25 repository tests**, including unreadable/ambiguous/background handling and ignore-region protection of real GT and duplicate detections. No training or weight updates were performed while constructing this collection.

## First fixed-model baseline

The **step-20,000** export was scored only after the freeze receipt was committed at `47d263a`. No annotations, membership, thresholds, or weights were changed after seeing its outputs. Both thresholds below were chosen before this collection was scored.

| Scope | Threshold | Detection precision | Detection recall | E2E F1 | Full-scene success |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Strict core: 173 images** | 0.5 | 67.83% | 98.87% | 46.90% | 38.73% |
| **Strict core: 173 images** | **0.8** | **97.08%** | **93.79%** | **58.62%** | **56.65%** |
| LPDS combined: 207 images | 0.5 | 67.38% | 92.86% | 47.97% | 38.65% |
| LPDS combined: 207 images | 0.8 | 97.20% | 87.39% | 60.93% | 56.04% |
| Detection supplement: 34 images | 0.8 | 97.67% | 68.85% | 74.58% | 52.94% |
| Same-source green control: 21 images | 0.8 | 100.00% | 100.00% | 78.95% | 80.95% |

At threshold 0.8 the strict core has **166/177 localized plates**, **102/177 exact localized-and-read plates**, and **98/173 completely correct scenes**. Conditional OCR accuracy among localized plates is **102/166 = 61.45%**. Core AP50 is 96.28%, using the pipeline's joint-score ranking. This supports the distinction between strong localization on these core scenes and substantially weaker exact transcription; it does not justify a high general E2E accuracy claim. At 0.5 there are more false positives; raising the threshold to the already established 0.8 improves precision without changing the 102 exact successes.

Supplement E2E F1 uses only 29 readable GT and exempts predictions matched to unreadable GT from the OCR denominator. It must not replace the core headline. The small green control is from the training source family and must not be pooled into external-domain claims. Full metrics at both fixed thresholds are in [baseline_step20000.json](baseline_step20000.json); checkpoint SHA-256, freeze hash, protocol, and no-calibration declaration are in [baseline_configuration.json](baseline_configuration.json). Identifying raw/scored predictions remain local under `runs/independent_validation_v1_step20000/`. Scalar summaries use a separate TensorBoard run there and checkpoint step 20,000.
