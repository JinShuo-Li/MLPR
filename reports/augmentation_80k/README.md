# Augmentation phase: 80,000 additional steps

This is a new training phase initialized from the archived **baseline step-20,000 weights**. The optimizer and schedule restart; the new phase counts from zero to **80,000 additional optimizer updates**, corresponding to 100,000 cumulative baseline-plus-phase updates if completed. This is not an exact optimizer continuation and does not reset or overwrite the original baseline. Physical batch size remains **32** on the local RTX 4080 SUPER; training uses BF16 at 512x896.

## Training-only data variation

The 252,154 training images and their source annotations remain unchanged. The training/held-out isolation check passed before launch. Every transformed instance retains its original text and instance ID.

- With probability 0.6, select an annotated plate and crop around its center, with bounded translation. The crop modes are tight (15%), medium context (50%), or wide context (35%). Width and height factors vary independently. The selected plate remains complete. Any cut neighboring plate is removed from full-object/OCR supervision and its visible polygon becomes an ignore region; it is never relabeled as background. Existing ignore regions are clipped and transformed as well.
- With probability 0.6, rotate uniformly from **-15 to +15 degrees**, expanding the canvas to preserve complete instances. Apply the same affine transform to all corners and ignore polygons, without reordering reading-direction corners.
- With probability 0.8, perturb RGB channels independently using gains 0.8–1.2 and offsets -10–10; optionally vary gamma from 0.75–1.35.
- With probability 0.15, apply mild noise or JPEG compression. There is no horizontal flip, character erasing, or aggressive blur. Not every sample receives every augmentation.
- Reduce procedural synthetic scenes from probability 0.5 to **0.15**, increasing real scene context while retaining some known-complete background and multi-instance supervision. Real source labels remain partial; crops do not magically make them exhaustive.

The sampler is source-aware with **capped inverse-frequency province factors** in [0.2, 5]. A scene uses the smallest factor among its readable Chinese province labels, so a rare secondary plate cannot drag a common co-occurring province into oversampling. Three non-Chinese initial labels in the source manifests are excluded from province-frequency estimation, without guessing replacement text. Rebalancing changes the effective source mixture; the exact expected source and readable-instance distributions are recorded in [sampling_plan.json](sampling_plan.json). These expectations are before random crop/composition, whose realized distributions vary.

An initial arithmetic-mean weighting proposal was rejected before the real run because multi-label co-occurrence increased the common province share. Relative to the configured source mixture without rebalancing, the final conservative scene weighting reduces expected readable-instance shares from approximately **30.7% to 20.8%** for the dominant CCPD province and **45.9% to 31.1%** for the dominant CRPD province. Their combined share falls from 76.6% to 51.9%. These are expectations computed from the current manifest and configured source mixture, not a reconstruction of realized historical batches. It improves coverage without pretending to produce a uniform 31-class distribution. Rare-label correctness still depends on source annotation quality.

## Recognition emphasis

The user-selected token weights are **2.0 for the Chinese first character** and **1.5 for `1` or `7`**. Weighted cross-entropy is normalized by the per-sequence sum of weights, including EOS and excluding PAD, so the total OCR loss scale remains comparable. Other supervised characters retain weight 1.

At positions whose GT is `1` or `7`, an additional coefficient-0.1 softplus margin loss encourages the true digit logit to exceed the other digit by one. It never substitutes a decoded character, applies a province prior at inference, or changes ground truth. No separate recognition head or vocabulary change was introduced. The existing vocabulary still cannot emit `O`; the frozen validation collection retains such targets.

Validation reports province accuracy among localized plates, province recall over all readable GT, and aligned `1→7` / `7→1` rates with their GT counts. Character comparisons use Levenshtein alignment rather than a raw positional zip, so insertions/deletions do not shift later counts. These conditional metrics complement E2E F1 and do not hide missed detections.

## Schedule, monitoring, and checkpoints

The new schedule uses head LR 1e-4, backbone LR 1e-5, 1,000-step warmup, and cosine decay over the full additional 80k steps. The already trained backbone is unfrozen immediately. GT crop conditioning decays over the first 1,000 new steps; OCR loss is active immediately. Denoising remains enabled.

The **unchanged frozen 173-scene core** is evaluated at initialization, step 200, every 1,000 steps, and the end, using the existing two-scale beam-3 protocol and the previously fixed **0.8** threshold. There is no threshold sweep. Evaluation disables TF32 float32 matmul approximations and restores training precision afterward. The dataset is now a validation set used for monitoring and checkpoint selection, so a separate future test is needed for an untouched final claim. It is never augmented or sampled into training.

`runs/augmentation_80k/` contains new logs and checkpoints. Save `last.pt` every 1,000 steps, `best.pt` by fixed-threshold validation E2E F1, and immutable numbered snapshots every 5,000 steps. TensorBoard on **port 6006** watches only the new run. Previous TensorBoard event directories are archived under `outputs/tensorboard_archive/`; baseline checkpoints, metrics, and predictions retain their original paths. Old curves are not spliced onto the new step counter.

```bash
conda activate lpr
python -m tools.validation_isolation --training-manifest data/manifests/project80/train.jsonl
python -m tools.preview_training_augmentation
python -m lpr.train --config configs/augmentation_80k.yaml \
  --initialize-from checkpoints/base_step_020000.pt
```

For recovery of this phase, use `--resume runs/augmentation_80k/last.pt` with the same config, instead of `--initialize-from`.

## Verification and checkpoint archive

The augmentation preview includes all five training sources and was inspected visually. An additional **1,000 real training scenes** passed geometry and text/instance correspondence checks. **31 repository tests** pass, including clipped-neighbor ignore handling, expanded-canvas rotation, multi-label sampling, PAD masking, targeted digit gradients, and aligned confusion metrics. A physical-batch-32 smoke run is required before the actual 80k launch; the launch receipt records measured speed and VRAM, not a promised end time.

The final-settings smoke completed **40 steps** at approximately **1.02 steps/second**, with **22.58 GiB peak allocated tensor memory**. The real 80k phase was then launched successfully and passed step 20 with finite losses/gradients. [Launch receipt](launch.json) records the process, schedule, event archive, and selected weights; [startup verification](startup_verification.json) includes the initial validation and actual training telemetry. Port 6006 was checked over HTTP and points only at the new run. Git pushes now use the repository's canonical renamed location, `JinShuo-Li/MLPR`.

The fresh step-zero evaluation reports **57.47% E2E F1 (100/177 exact plates)**, compared with 58.62% (102/177) in the earlier combined-manifest evaluation. Archived model tensors are identical and the frozen annotations are unchanged. Batching/execution differ, but the specific numerical cause of the two changed strings has not been isolated; this is not a learning regression. Use the recorded new step-zero result for within-run progress, and align evaluation conditions before comparing small deltas across runs.

Original full training snapshots at **15,000 and 20,000** baseline steps are stored in the private [Hugging Face checkpoint repository](https://huggingface.co/jinshuoli/vit-detr-alpr-checkpoints). Both files are 414,184,445 bytes, and remote LFS SHA-256 values match local hashes. See [archive receipt](../checkpoint_archive/receipt.json). The archive contains optimizer/RNG state as well as model weights; it is separate from the new phase and contains no raw images.
