# ViT-DETR ALPR

[Image input utilities](docs/image-input.md): supported formats, resource limits,
and validation used by the desktop GUI.

[Windows desktop GUI](mlpr_gui/README.md) · [Windows release build](mlpr_packaging/README.md)

**Detect and read multiple license plates directly from a full image.**

[Results gallery: 10 challenging successes and 5 failures](https://jinshuo-li.github.io/vit-detr-alpr/) · Randomly sampled from the frozen independent core using the final step-20,000 model.

The [new augmentation phase](reports/augmentation_80k/README.md) plans **80,000 additional steps** from the baseline step-20,000 weights, with batch 32, plate-centered crops, ±15° rotation, RGB variation, capped province balancing, and weighted province/`1`/`7` recognition. Baseline full checkpoints at 15k and 20k are archived in a private [Hugging Face repository](https://huggingface.co/jinshuoli/MLPR).

The ongoing phase now adds [native-resolution RGB region encoding and a visual province head](reports/native_roi_80k/README.md), continuing the existing step counter and optimizer state. Its total endpoint remains 80,000. Current native-model parameter count is **34.57M**; historical examples and results below retain their original checkpoint labels.

[ICCV-style paper draft](paper/main.pdf) · [Supplementary notes](paper/supplementary.pdf) · [LaTeX sources and evidence](paper/README.md). The manuscript includes an architecture diagram, a 3 x 4 comparison teaser and five-metric score plot, pretrained-system comparisons, measured component analysis, and the observed training trace. The manuscript lists Jinshuo Li as its author. The staged schedule is 100k cumulative updates; final-endpoint and expanded-data measurements remain pending.

A PyTorch implementation combining a pretrained Vision Transformer, **16 learned plate queries**, a deformable DETR decoder, and a shared autoregressive text decoder. Queries represent plate instances; characters are decoded inside each predicted region.

The project includes dataset preparation and auditing, mixed-source training, checkpoint recovery, full-image evaluation, multiscale inference, and TensorBoard monitoring. The model has **34.47M parameters** and completed **20,000 optimizer steps** on **252,154 training images** with physical batch size **32**. Examples below remain the historical **step-7,000** snapshot. The [completed-run audit](reports/training_postmortem/README.md) explains the generalization failures; the [new frozen validation set](reports/independent_validation_v1/README.md) separates 173 strict-core scenes, 34 detection-supplement scenes, and 21 same-source green controls.

[Successes](#prediction-examples) · [Failures](#failure-cases) · [Results](#results) · [Quick start](#quick-start) · [Training](#training) · [Documentation](#documentation)

## Prediction examples

Three selected successful **CRPD-multi project-validation** cases, each with **three plates**. All nine plates are localized at box IoU ≥ 0.5 and recognized with exact full-string matches, with no extra accepted detections in these images. These are qualitative success examples; aggregate results follow below.

Colored rectangles are **predicted boxes**; dashed white outlines are **predicted quadrilaterals**. Lower panels show predicted-region crops, decoded text, detection confidence, OCR confidence, and combined score. Inference uses no ground-truth regions or text. All examples use step-7,000 weights and the fixed multiscale protocol.

### Case 1 — Mixed front and rear views

![Three plates correctly detected and read across front and rear vehicle views](docs/assets/showcase/multi_plate_01.jpg)

### Case 2 — Different distances and partial vehicle occlusion

![Three plates correctly detected and read at different distances](docs/assets/showcase/multi_plate_02.jpg)

### Case 3 — Foreground van and two distant cars

![Three plates correctly detected and read on a van and two distant cars](docs/assets/showcase/multi_plate_03.jpg)

Source: [CRPD](https://github.com/yxgong0/CRPD). All examples belong to the custom project validation split, independently of original source train/test filenames. [Prediction metadata](docs/assets/showcase/predictions.json) contains the actual boxes, quadrilaterals, scores, and verification. The [renderer](tools/render_readme_examples.py) reproduces these figures from local data and saved predictions.

## Failure cases

Three selected failures from the **same step-7,000 checkpoint, reviewed validation pool, and fixed multiscale protocol** as the success examples. Every GT plate is localized in these cases; the failures are transcription errors or an extra output, not missing detections. GT text is shown for comparison after inference, never supplied to the model.

Green boxes indicate correctly read predictions, red boxes indicate OCR errors, and amber boxes indicate extra detections. Dashed white outlines remain predicted quadrilaterals. These are diagnostic examples, not estimates of failure frequency.

### Failure 1 — Wrong province character in a night scene

All three plates are localized, but one province character is wrong despite a combined score of **0.912**. Only two of three complete strings are correct; exact-match E2E scoring and full-scene success penalize this error.

![Night scene with three localized plates and one incorrectly recognized province character](docs/assets/failures/failed_case_01.jpg)

### Failure 2 — Two queries produce the same plate

Four GT plates are detected and read correctly, but **five predictions** pass the threshold. Two queries output the same physical plate and survive cross-scale association. The extra prediction is a false positive even though its string is correct, so full-scene success fails. Cross-scale association alone does not suppress within-scale query duplicates.

![Four plates with five accepted predictions because two queries duplicate the same plate](docs/assets/failures/failed_case_02.jpg)

### Failure 3 — High-confidence character confusion under blur

The single plate is localized, but **G is decoded as 0**, producing the wrong full string with a combined score of **0.953**. A high detection/OCR score does not guarantee exact transcription, and localization accuracy alone does not establish recognition accuracy.

![Blurred plate with correct localization but a high-confidence G-to-zero transcription error](docs/assets/failures/failed_case_03.jpg)

Sources: [CRPD](https://github.com/yxgong0/CRPD) for the night and duplicate cases; [CCPD](https://github.com/detectRecog/CCPD) for the blurred case. [Failure metadata](docs/assets/failures/predictions.json) preserves predictions, GT comparison text, matching results, and error labels. Reproduce the figures with `python tools/render_readme_failures.py` in the prepared local workspace.

## Results

On the new **173-image frozen independent core**, the final **step-20,000** model at the previously fixed **0.8** threshold achieves **58.62% E2E F1**, **93.79% detection recall**, and **56.65% full-scene success**. There are **102 exact localized-and-read plates out of 177**, so localization alone overstates recognition quality. Membership was frozen before scoring; no holdout calibration or fine-tuning was performed. [Dataset audit, scope, and complete baseline](reports/independent_validation_v1/README.md).

The individually reviewed monitoring pool contains **105 images, 138 plates, and 132 OCR-eligible plates**, including **26 multi-plate images**. Unverifiable transcripts are masked for OCR while retaining their detection targets.

Both columns use the **same step-7,000 weights and images**. Enhanced settings were selected at step 4,000 and kept fixed afterward.

| Metric | Single-scale greedy | Multiscale + beam 3 |
| --- | ---: | ---: |
| E2E precision | 62.59% | **76.60%** |
| E2E recall | 65.91% | **81.82%** |
| E2E F1 | 64.21% | **79.12%** |
| Full-scene success | 64.76% | **72.38%** |
| Detection recall | 99.28% | **100.00%** |

**E2E success** requires a one-to-one box match at IoU ≥ 0.5 and an exact full transcription. **Full-scene success** requires all plates to be localized, all readable plates to be read correctly, and no extra detections. OCR-masked plates still require detection.

This small validation pool is reused for protocol selection and monitoring. These intermediate results are not an independent test benchmark or an official CCPD/CRPD leaderboard result. Wider source annotations contain known omissions. See the [annotation review](reports/annotation_review/README.md), [protocol comparisons](reports/inference_protocol/README.md), and [step-7,000 snapshot](reports/inference_protocol/step7000_fixed_protocol.json).

Subsequent inspection also found transcription errors and a real plate identity shared with training under different source labels. The historical pool curves remain monitoring evidence; they do not establish independent generalization.

### External evaluation before fine-tuning

Frozen **step-15,000** weights were evaluated without threshold calibration or weight updates.

All **12,590 newly acquired plate crops** were also evaluated. The unchanged full-scene pipeline has **0% exact text accuracy** on these tightly cropped inputs, with frequent multiple detections inside a single plate. A separately labeled exploratory diagnostic resizes the crops to training-like scale and supplies their region to OCR, obtaining **33.65% exact text accuracy** over all 12,590 images. It changes scale/context and bypasses predicted localization and instance conditioning, so it is **not E2E** and does not replace the original pipeline result. [Complete aggregate results and limitations](reports/external_evaluation_step15000/README.md), [dataset scope and reproduction](docs/external_evaluation.md).

The newer native-ROI model reaches **759/934 = 81.26%** top-1 exact accuracy on the frozen **OOD-Crop** subset at phase step 33,000. This is crop recognition, with 94.65% Zhejiang images, rather than full-scene E2E accuracy. [Stage results](reports/external_stage_sample_step33000/README.md), [data quality](reports/crop_quality/README.md).

### Fixed ID-1000 baseline comparison

The exact 1,000-image same-source test selection is frozen as `id_test_1000_v1`; future comparisons reuse its membership, ordering, and labels. It contains 1,019 annotated readable plates. All systems use one-to-one IoU >= 0.5 and exact transcription scoring.

| System | E2E F1 | Complete-scene success | Localized OCR exact |
| --- | ---: | ---: | ---: |
| MLPR, phase step 33,000 | **94.79%** | **93.80%** | **95.96%** |
| HyperLPR3 high | 86.35% | 85.00% | 87.78% |
| YOLOv5 + plate OCR | 80.66% | 79.80% | 81.81% |
| YOLOv8 + plate OCR | 74.03% | 73.30% | 74.58% |

These are public pretrained systems at declared native operating points, with different inference budgets and unknown baseline pretraining overlap. The two YOLO systems share OCR weights. Original scene annotations are partial or target-only. [Protocols, per-source scores, integrity checks, and reproduction](reports/id_baselines_v1/README.md).

### Single-image latency

Measured with the model loaded and warmed up, including image decoding, preprocessing, both scales, beam-3 OCR, fusion, and filtering.

| Device | Precision | Median | P90 |
| --- | --- | ---: | ---: |
| RTX 4080 SUPER, shared with training | BF16 | **297 ms** | 404 ms |
| Xeon Platinum 8352V, 8 CPU threads | FP32 | **1,767 ms** | 2,142 ms |

Five source-stratified images, including multi-plate scenes, were measured repeatedly. These are shared-machine measurements, not isolated deployment benchmarks. [Measurement details](reports/inference_protocol/README.md#warm-single-image-latency).

## Model

```mermaid
flowchart LR
    A[Full image] --> B[ViT-Small/16 + native detail features]
    B --> C[Multi-scale feature pyramid]
    C --> D[6-layer deformable DETR decoder]
    Q[16 learned plate queries] --> D
    D --> E[Presence, box, quadrilateral, type]
    E --> F[Predicted-region feature sampling]
    B --> F
    F --> G[4-layer shared text decoder]
    G --> H[Plate strings and confidence]
```

- **Spatial detail:** stride-8/16/32 detection features and a native stride-4 recognition path.
- **Instance supervision:** geometric Hungarian matching, intermediate detection losses, training-only isolated denoising queries, and consistent box/text instance correspondence.
- **Recognition:** an 8×32 bilinear quadrilateral feature sampler and autoregressive character decoder with EOS termination. Sampling is a bilinear surface warp, not an exact homography.
- **Partial labels:** real scenes supply positive and duplicate-background supervision; procedural compositions supply known-complete foreground/background labels. Unreadable text remains a detection target.
- **Capacity:** 16 plate queries per scale. Reliable handling of scenes beyond this capacity requires an explicit overflow policy and additional validation.

## Quick start

### Install

The measured environment uses Python 3.12, PyTorch 2.8.0 / CUDA 12.8, and timm 1.0.31.

```bash
git clone https://github.com/JinShuo-Li/MLPR.git
cd MLPR
conda env create -f environment.yml
conda activate lpr
python -m pip install -e . --no-deps
python -m pytest -q
```

The pinned environment is CUDA-oriented. Training requires CUDA; the image inference entry point also supports CPU. Datasets and checkpoint weights are local artifacts and are not included in a clone.

### Recognize an image or directory

```bash
python -m lpr.infer \
  --checkpoint runs/mixed_pilot/last.pt \
  --input path/to/image.jpg \
  --protocol configs/inference_reviewed.json \
  --output runs/predictions.json
```

`--input` also accepts a directory of JPG/JPEG/PNG files. Add `--device cpu` for CPU inference. Output JSON includes transcriptions, original-image pixel boxes and quadrilaterals, detection/OCR confidence, combined score, query indices, and decoder length-limit flags.

An exported checkpoint's embedded protocol is used automatically unless `--protocol` overrides it. Without an explicit or embedded protocol, inference uses the original single-scale greedy path. `--threshold` overrides the acceptance threshold.

### Selected inference settings

| Setting | Value |
| --- | --- |
| Input scales, height × width | 512×896 and 768×1344, prepared from the original image |
| Text decoder | Beam search, width 3 |
| Cross-scale association | One-to-one predicted-box IoU matching at 0.5 |
| Text selection | Higher OCR confidence within each matched pair |
| Detection confidence | Maximum within each matched pair |
| Acceptance | Detection confidence × OCR confidence ≥ 0.5 |
| Crop expansion | None |

Unmatched scale candidates remain eligible until filtering. The protocol uses no GT crops, GT plate counts, or plate-string lexicon. OCR confidence is a length-normalized token score, not a calibrated whole-string correctness probability. [Full protocol](docs/inference_protocol.md).

A prior version evaluated optional post-fusion duplicate suppression. On a 50-image convenience sample, IoU 0.5 removed two duplicate boxes and raised CRPD-multi full-scene success from 61.76% to 64.71%; that smoke test is not an independent effect estimate. The current CLI does not expose the `--dedup-iou` option.

### Desktop GUI

The desktop app imports local images and displays detected plates, rectified crops, and HSV-based color estimates. An independent inference process keeps the window responsive and preloads the model.

Put the team-issued checkpoint at `weights/best.pt`. On Windows, run `Start_MLPR_GUI.bat`. On Linux or macOS, activate the existing model environment and run `python -m mlpr_gui.launch` from the repository root. The launcher installs the Qt dependency only if it is missing.

The [desktop guide](mlpr_gui/README.md) covers platform requirements, verification status, and CPU/CUDA settings in `config.json`. To build an EXE or run an existing Windows package, see the [Windows release guide](mlpr_packaging/README.md).

## Data

The mixture includes CRPD-multi, CRPD-double, CCPD-base, CCPD-Green, and CCPD robustness subsets.

| Custom project partition | Images |
| --- | ---: |
| Training | **252,154** |
| Validation pool | 31,518 |
| Test pool | 31,518 |
| Total retained unique images | **315,190** |

The approximately 80/10/10 source-stratified split groups readable plate identities and exact-image duplicates. Known readable-identity and exact-image overlap across project splits is checked; camera independence is not established. The reviewed 105-image pool is a validation subset.

Blur, glare, low contrast, and small plates are retained. Invalid geometry, conflicting duplicate annotations, missing transcripts, and unknown scene coverage are handled explicitly. Downloaded source labels are not assumed exhaustive.

```bash
python tools/download_sources.py crpd_double ccpd_green ccpd_2019
# Extract the author-provided CRPD-multi archive into data/raw/CRPD_multi.
python tools/prepare_dataset.py --minimum-train-images 30000
python tools/project_split.py
python tools/visualize_quality.py --manifest data/manifests/project80/train.jsonl
```

The reviewed pool additionally requires the documented individual review decisions and `python tools/build_reviewed_pool.py`. Training expects prepared manifests and `READY.json`. See [local operation](docs/implementation.md) and the [data audit](docs/data-audit.md) for source layout and preparation details.

Raw datasets, full prediction dumps, checkpoints, and credentials stay outside Git. The three successful and three failed README previews are the selected visualization artifacts included here; source dataset terms continue to apply.

## Training

```bash
python -u -m lpr.train --config configs/mixed_pilot.yaml

# Restore model, optimizer, step count, and RNG state.
python -u -m lpr.train --config configs/mixed_pilot.yaml \
  --resume runs/mixed_pilot/last.pt
```

Configuration: **batch 32**, 512×896 input, BF16, AdamW, 500-step warmup, head/backbone learning rates 2e-4 / 2e-5. The recognition curriculum transitions from GT/jittered to predicted regions by step 4,000. Checkpoints and periodic validation run every 1,000 steps. Resume starts a new shuffled data-worker iterator; it is not sample-exact continuation.

The complete local train → validation calibration → test → export workflow is:

```bash
python tools/run_experiment.py --config configs/mixed_pilot.yaml
```

This writes metrics and an `inference.pt` export locally. GitHub report publication is a separate explicit `--publish-report` option. Local checkpoint weights have not been published.

### TensorBoard

```bash
tensorboard --logdir runs --host 0.0.0.0 --port 6006

# Optional: evaluate new checkpoints in spare VRAM alongside training.
python tools/watch_inference.py
```

| Prefix | Meaning |
| --- | --- |
| `train/` | Losses, learning rate, throughput, gradients, and GPU telemetry |
| `validation/` | Historical original 95-image preview |
| `validation_reviewed/` | Reviewed pool with the original in-process protocol |
| `validation_inference_control/` | Fixed single-scale greedy control, batch 1 |
| `validation_multiscale_fixed/` | Selected fixed two-scale beam-search protocol |

The optional watcher requires the local reviewed pool, checkpoint, and saved run protocol; its CUDA allocator is capped at 12% of device capacity. Pool and inference-protocol changes must remain distinguishable in curves.

## Evaluation

```bash
python -m lpr.evaluate \
  --checkpoint runs/mixed_pilot/last.pt \
  --manifest data/manifests/project80/val_reviewed.jsonl \
  --protocol configs/inference_reviewed.json \
  --output runs/reviewed_evaluation.json
```

Use `--calibrate` on validation only. The final workflow calibrates the selected protocol's threshold on validation with its detection-recall floor, then fixes the threshold for test. Localization-conditional OCR accuracy and GT-region diagnostics are distinct from full-image E2E performance. [Metric definitions](docs/inference_protocol.md#metric-definitions).

## Repository layout

```text
src/lpr/       Model, data, losses, training, inference, and evaluation
configs/       Executable training and inference configurations
tools/         Data preparation, audits, visualization, benchmarks, and monitoring
tests/         Matching, geometry, data, metric, and inference invariants
docs/          Design, implementation notes, and prediction previews
reports/       Measured results and annotation-review evidence
data/          Local datasets and manifests (ignored)
runs/          Local checkpoints, predictions, logs, and TensorBoard events (ignored)
```

## Documentation

- [Implementation and local operation](docs/implementation.md)
- [Inference protocol, E2E metrics, and experiments](docs/inference_protocol.md)
- [Architecture](docs/architecture.md) and [matching / query-collapse prevention](docs/matching-and-collapse.md)
- [Training design](docs/training.md) and [data pipeline](docs/data-pipeline.md)
- [Source dataset evidence](docs/datasets.md) and [actual data audit](docs/data-audit.md)
- [Individual annotation review](reports/annotation_review/README.md)
- [Inference comparisons and latency](reports/inference_protocol/README.md)
- [Full acquired external-data evaluation](reports/external_evaluation_step15000/README.md)
- [References](docs/references.md)

Original design documents contain proposals and alternatives; executable configurations, implementation notes, and measured reports describe current behavior. This is an ongoing Chinese-license-plate research project with limited domain and dense-scene validation.
