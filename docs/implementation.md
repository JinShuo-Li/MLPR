# Implementation and Local Operation

The repository now includes an executable single-GPU implementation. The original architecture and training documents remain the design proposal; this document describes the actual initial implementation. Measured evaluation results will be recorded separately after training.

## Implemented model

- ImageNet-pretrained ViT-Small/16, with interpolated spatial positions and key masks for padded image patches.
- A convolutional stride-8 detail branch combined with ViT stride-16 features and a stride-32 level.
- A native stride-4 recognition detail path, selected after visual inspection showed many plates have few pixels after resizing. Regional grids are packed per image so the full feature map is not copied once per plate.
- Six detection decoder layers using query self-attention and pure-PyTorch multi-scale deformable cross-attention.
- Sixteen independent learned content queries, trainable reference boxes, and iterative box refinement.
- Presence, axis-aligned box, ordered quadrilateral, and auxiliary plate-type heads.
- An 8-by-32 bilinear quadrilateral regional sampler and a shared four-layer autoregressive character decoder. The sampler is a bilinear surface warp, not an exact homography.
- Geometric Hungarian matching, intermediate detection losses, training-only isolated denoising queries, and matched-instance text supervision.
- A GT/jittered-to-predicted-region curriculum, with predicted coordinates initially detached from OCR gradients.
- Full-image evaluation and inference that do not accept GT regions as input.

The development model is approximately 34.5 million parameters, of which 21,665,664 belong to the pretrained ViT. The exact total changes slightly with the training vocabulary and is written to each run's metadata.

## Environment

The local Conda environment is named `lpr`. It uses PyTorch 2.8.0 with CUDA 12.8, torchvision 0.23.0, and timm 1.0.31. The local GPU reports an RTX 4080 SUPER with approximately 32 GiB of memory.

```bash
conda env create -f environment.yml
conda activate lpr
python -m pip install -e . --no-deps
python -m pytest -q
```

The existing local environment was cloned from the available base environment and then supplied with the training dependencies. The provided environment specification is a smaller reproducible setup.

## Data preparation

```bash
python tools/download_sources.py crpd_double ccpd_green ccpd_2019
python tools/prepare_dataset.py --minimum-train-images 30000
python tools/project_split.py
python tools/visualize_quality.py --manifest data/manifests/project80/train.jsonl
```

CRPD-multi was obtained from the author's Drive ID `1Ud1QB-y9kXCWf1J9pegpMUnW5wkPgvis` and must also be extracted under `data/raw/CRPD_multi`. Source archives, hashes, derived manifests, quality reports, and visual contact sheets stay under the ignored `data/` directory.

Source preparation records the author splits. The project split tool builds an approximately 80/10/10 source-stratified split, grouping plate identities and exact-image duplicates to avoid known identity leakage. Original membership remains in `original_split`. Final counts are 252,154 training, 31,518 validation-pool, and 31,518 test-pool images. These are custom project splits, not official benchmark splits. Camera independence is not established.

The user accepts blurred cases. Blur, contrast, exposure, and resized plate size are diagnostic metrics; they do not exclude images or mask trusted text. Broken geometry and conflicting duplicate annotations are excluded. Missing text and the CRPD unreadable-character placeholder are masked for OCR while remaining detection targets. The `READY.json` marker requires at least 30,000 prepared training images.

## Important change after visual inspection

Visual inspection of CRPD-multi revealed visible plates without annotations. It is therefore unsafe to label every unmatched full-scene query as background.

Real scenes use positive supervision and background supervision only for unmatched duplicate predictions overlapping labeled plates. Unknown regions receive no background loss. Procedural scenes composed solely of labeled real plate pixels provide known-complete targets, including zero-plate scenes. They supply the ordinary unmatched-query background loss. The initial synthetic probability is 0.5.

This is an explicit partial-annotation training extension motivated by the actual data. Its transfer quality needs measurement; synthetic backgrounds do not establish real-world background performance. Evaluation against incomplete official labels can count detections of unlabeled real plates as false positives, so reported numbers must carry this limitation.

## Initial mixed-data run

The user fixed the physical batch size at **32**, with no gradient accumulation, and requested **20,000 optimizer steps**. The run uses 512-by-896 aspect-preserving images, BF16, AdamW, head learning rate 2e-4, and backbone learning rate 2e-5. Validation/checkpointing occurs every 1,000 steps, with early sanity evaluations at steps 250 and 500. The first 200 steps freeze the ViT, warmup lasts 500 steps, and the GT-region probability reaches zero at step 4,000. The run directory retains the name `mixed_pilot` for continuity.

```bash
python -u -m lpr.train --config configs/mixed_pilot.yaml
```

The training entry point rejects an unready or undersized mixed dataset. Raw data must finish preparation and visual checks before this command is started.

Source probabilities are 0.25 CRPD-multi, 0.20 CRPD-double, 0.30 CCPD-base, 0.10 CCPD-Green, and 0.15 CCPD challenge/robustness sources, followed by procedural composition with probability 0.5. These are source-sampling probabilities rather than a claim that every source record is visited in the run.

## TensorBoard

```bash
tensorboard --logdir runs --host 0.0.0.0 --port 6006
```

Training logs include individual loss terms, gradient norms, learning rate, regional curriculum probability, throughput, peak CUDA allocation, and periodic validation metrics.

## Evaluation

```bash
python -m lpr.evaluate --checkpoint runs/mixed_pilot/best.pt \
  --manifest data/manifests/project80/val.jsonl \
  --output runs/mixed_pilot/validation.json --calibrate

python -m lpr.evaluate --checkpoint runs/mixed_pilot/best.pt \
  --manifest data/manifests/project80/test.jsonl \
  --output runs/mixed_pilot/test.json --threshold VALIDATION_THRESHOLD
```

Replace `VALIDATION_THRESHOLD` with the threshold from the project validation report; do not tune it on test data. Project evaluation manifests are documented source-stratified subsets of the custom holdout pools, with all project CRPD-multi holdouts included. The complete custom holdouts are retained as `val_pool.jsonl` and `test_pool.jsonl`. Original source manifests remain under `data/manifests/mixed`. The periodic preview is stratified across sources.

The durable controller `python tools/run_experiment.py --publish-report` runs training, calibrates on project validation, evaluates project test, exports an inference checkpoint, generates aggregate reports, and publishes those reports to GitHub. Its current phase and training PID are recorded in `runs/mixed_pilot/orchestration.json`. Identifying image samples and checkpoints are not published.

No NMS is applied. Duplicate predictions count as false positives. OCR metrics distinguish localization-conditional accuracy from full end-to-end F1. An optional GT-region diagnostic is labeled separately and uses zero instance conditioning, so it is not identical to the matched-instance training path.

## Inference and checkpoints

```bash
python -m lpr.infer --checkpoint runs/mixed_pilot/best.pt \
  --input path/to/images --output runs/predictions.json
```

Outputs include pixel-space boxes and quadrilaterals in the original image, separate detection/text confidence, query indices, text, and length-limit flags.

Checkpoints save model, optimizer, configuration, vocabulary, step, threshold, and Python/NumPy/Torch RNG state. Resuming starts a fresh shuffled data-worker iterator; it is optimizer-resumable, not guaranteed sample-exact continuation. Dataset and model artifacts are intentionally not pushed to GitHub.
