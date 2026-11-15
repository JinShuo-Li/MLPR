# External evaluation before fine-tuning

Evaluate frozen step-15,000 weights before using any newly acquired data for
fine-tuning. The original training run is independent of this evaluation.

## Acquired inputs

| Source | Evaluated input | Scope |
| --- | --- | --- |
| [Chinese license plate recognition upload](https://huggingface.co/datasets/richjjj/chinese_license_plate_rec) | 10,701 upstream train crops and 1,889 upstream validation crops | All 12,590 images from the upload's 2025 root `train` and `val` LMDBs; older and synthetic subdirectories are excluded |
| [LSV-LP author repository](https://github.com/Forest-art/LSV-LP) | 900 frames, three sequences, 1,212 annotated plates | Entire downloaded author sample, **not** the complete LSV-LP release |

No confidence, blur, difficulty, or source-split subsampling selects evaluation
images. The crop set has 3,531 distinct label strings; repeated labels and nearby
video frames are not independent observations. Upstream crop train and validation
partitions share 1,017 label strings. Neither partition has been used to update
this model's weights.

Exact label-string and image-byte-hash checks find zero overlap between either
new collection and each of the existing train, validation-pool, and test-pool
manifests. These checks do not establish vehicle, camera, near-duplicate, or
visual independence; upstream label errors can hide real shared identities.

The crop source is concentrated in Zhejiang: 11,861 of 12,590 images. Report
identity and province macro averages alongside image accuracy. A manual audit of
107 stratified crop images, covering 90 label strings, found their labels visually
consistent. This sample does not certify every annotation.

LSV-LP annotations include 25 unreadable plates, which remain detection targets.
Another 198 readable annotations contain `I`, absent from the model vocabulary.
Keep them in the primary OCR denominator. Visual inspection found at least one
such label represents a printed numeral `1`; a separately labeled `I` to `1`
sensitivity analysis must not replace the original-label result. Some visible
partial plates are omitted by the source. Exhaustive scene annotation is not
certified.

The community `treeandgrass/License-plate-data-set` archive was also inspected but
is excluded: it lacks localization annotations and sampled images include
incorrect filename transcriptions, novelty plates, and multiple visible plates.
It is not an additional clean evaluation set.

## Frozen inference

- Checkpoint: `checkpoints/base_step_015000.pt`, preserved independently of the
  mutable training checkpoints.
- Inference: `configs/inference_reviewed.json`, scales 512 x 896 and 768 x 1344,
  beam width 3, zero crop margin, joint-score threshold 0.5.
- Predicted regions only; ground truth is used for scoring, never candidate choice.
- No threshold calibration on external data, no weight updates, and no NMS.
- Image and regional batches bound memory while the original training continues.
  These resource settings are recorded with the run.

Provided plate crops have no annotated detection geometry. Score top-ranked
accepted text, character error rate, missing outputs, and extra outputs. A correct
string among lower-ranked candidates is only a secondary diagnostic. Do not call
these numbers full-scene E2E results or report AP against the input crop extent.

For LSV-LP frames, report detection and E2E metrics against the supplied boxes and
strings, with per-sequence results. E2E requires IoU at least 0.5 and exact text.
Unreadable plates contribute to detection and scene completeness, but not exact
text scoring. Scores reflect source annotation errors and omissions as well as
model errors. Empty frames remain in the evaluation.

## Reproduction

Install `requirements-training.txt` in the `lpr` environment. Put the two LMDB
directories under `data/raw/finetune_sources/chinese_rec_2025/{train,val}` and
extract the author archive under `data/raw/finetune_sources/LSV-LP-samples`.

```bash
python tools/prepare_external_evaluation.py
python tools/evaluate_external.py --batch-size 4 --region-batch-size 32
```

Preparation decodes every image, preserves its source bytes, validates source
quadrilaterals, and writes local manifests. Do not rerun preparation while an
evaluator is reading the extracted files. Evaluation caches complete scales and
writes `COMPLETE.json` only after both input collections finish. Raw images,
identifying predictions, manifests, and weights stay outside Git. Published
reports contain aggregate metrics and dataset limitations.

```bash
python tools/summarize_external_evaluation.py
```

Cached scales are accepted only when checkpoint, manifest, and semantic-protocol
fingerprints match. Batch-size changes are resource settings and do not invalidate
the cache. Output-directory reuse with different weights or labels fails explicitly.

## Exploratory crop-scale diagnostic

The unchanged full-scene pipeline failed on tightly cropped plate inputs, with
multiple accepted regions inside individual plates. A separate provided-region
diagnostic fits each crop within 192 x 96 pixels, centers it on a mean-color
512 x 896 canvas, and decodes the known input extent with zero instance condition,
beam width 3, and no confidence rejection. All acquired crops are included.

```bash
python -m tools.evaluate_crop_regions
python tools/summarize_external_evaluation.py
```

This protocol was chosen after the original failure and an eight-image smoke
test. It changes scale/context, supplies a region, and removes instance
conditioning, so it is exploratory and cannot establish a single causal factor.
It does not update weights and is not full-scene E2E performance. The original
pipeline results remain published separately.

The earlier reviewed 105-image pool is a monitoring/protocol-selection pool,
not a clean independent benchmark: subsequent inspection found source
transcription errors and a real plate identity shared with training under
different source labels. External results should not be conflated with its
historical curves.
# Project OOD designation

Both acquired external datasets are designated **OOD** in project reporting: **OOD-Crop** (12,590 provided plate crops) and **OOD-Scene** (900 frames from the LSV author sample). This user-approved grouping applies to subsequent evaluations and the [step-33,000 random-1,000 stage report](../reports/external_stage_sample_step33000/README.md). Input formats and metric scopes remain separate, and existing overlap audits and provenance remain unchanged.

