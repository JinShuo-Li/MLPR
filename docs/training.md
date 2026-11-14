# Training Plan

All schedules and hyperparameters are proposed starting settings. Select hardware-dependent values only after measuring memory, throughput, and validation behavior.

## Phase 0: data and implementation audit

Audit label coverage, vocabulary, coordinate order, official split rules, duplicate frames, unreadable text, and plate-count overflow. Build a verified small panel with negative, single-, double-, and crowded scenes. Render overlays after every geometric transformation.

Overfit approximately 32 to 64 verified images with augmentation disabled. Verify detection, matching, readable OCR, and zero-object behavior. If this fails, do not compensate by adding regularizers or more data.

## Phase 1: OCR warm start

Train the recognition branch on GT plate regions with synthetic and approved real plate crops. Use the same regional feature/encoder path intended for the model, rather than transferring incompatible crop features without checking.

Cover seven/eight-character and supported special formats, double-line layouts, blur, compression, lighting, and plausible perspective. Add localization jitter after clean crops work. Avoid a synthetic generator whose font or background uniquely identifies text.

Select by exact plate accuracy and character error rate on held-out readable crops. Record whether each evaluation uses clean GT, jittered GT, or predicted regions.

## Phase 2: detection warm start

Train detection with geometry-only Hungarian matching, auxiliary decoder losses, and trusted full-scene annotations. Optionally freeze the ViT initially and unfreeze it with a lower learning rate. Freezing is a memory/optimization experiment, not a requirement.

Start multi-plate examples early. A trial batch mixture is 25% verified single-plate scenes, 50% real multi-plate scenes, 15% audited negative scenes, and 10% synthetic compositions. If that many true negatives are unavailable, do not relabel arbitrary images as negative. Sampling ratios are tunable and the validation distribution remains natural.

With a small CRPD-multi training subset, oversampling can overfit particular scenes. Sample camera/sequence groups, cap repeats, and monitor unseen-camera performance. Synthetic compositions complement rather than replace real crowded scenes.

Introduce denoising only after assignment and loss checks work, then compare with the same training budget.

## Phase 3: joint fine-tuning

Load the detector and OCR warm starts. Ramp text loss from 0 to its target over roughly the first 10% to 20% of joint steps. Anneal the GT/jittered crop path to predicted matched regions, reaching predicted regions only for the last part of training. Validate with predicted regions throughout.

Initially detach region coordinates from OCR gradients. Test a differentiable quadrilateral sampler later, with finite-gradient checks around valid and nearly degenerate quads. Corner regression must continue to anchor physical localization. Reject or mask invalid sampled regions explicitly; do not let NaNs or off-image crops silently contribute text losses.

If detection improves while text accuracy degrades, compare GT-region OCR with predicted-region OCR to isolate localization, feature resolution, and language-model shortcut problems.

## Initial optimizer settings

| Setting | Initial proposal |
| --- | --- |
| Optimizer | AdamW |
| Decoder/head learning rate | 1e-4 |
| Pretrained backbone learning rate | 1e-5 |
| Weight decay | 0.05; explicitly exclude biases/norm parameters where appropriate |
| Effective image batch size | 16 to 32 if feasible; otherwise accumulate gradients |
| Warmup | First approximately 3% of optimizer steps |
| Schedule | Cosine decay |
| Gradient clipping | Global norm 0.1 as an initial conservative setting |
| Precision | BF16 on supported hardware, otherwise tested FP16/FP32 path |
| Checkpoint selection | End-to-end readable-plate F1 and detection recall, with fixed validation policy |
| Random seeds | Three for the chosen final comparison when budget permits |

Do not state an epoch count or expected accuracy as a guarantee. An initial budget of 30 to 60 epochs is a pilot only and must be interpreted against dataset size, repeated sampling, and optimization steps. Report image exposures and optimizer steps so comparisons are meaningful.

## Augmentation rules

Apply consistent geometry to images, boxes, and corners. Keep characters in their physical orientation: horizontal flips produce mirrored text and are disabled in the baseline. Random erasing, crops, blur, and severe downscaling may destroy readability; update text masks or reject the augmentation accordingly.

Begin with modest photometric changes, compression, perspective, and scale changes. Use aggressive mosaic/copy-paste only as ablations because small plates can become unreadable and source backgrounds may contain unlabeled plates.

A cropped partial plate remains a detection target only under the documented visibility policy; it must not keep a full readable transcription if the text is no longer visible.

## Failure diagnosis

| Observation | First investigation |
| --- | --- |
| Loss finite but all outputs background | Label conversion, no-object weighting, invalid boxes, missing features, gradients |
| Good single-plate performance, poor crowded recall | Training count distribution, missed annotations, 16-query cap, small-plate detail |
| Good GT-region OCR, poor end-to-end OCR | Corner errors, crop margins, predicted-region curriculum, feature sampling |
| Good character error rate, poor exact plate accuracy | Length/EOS behavior, rare symbols, repeated errors, layout policy |
| Good training, weak validation | Frame/vehicle leakage, scene memorization, source shortcuts, oversampling |
| Frequent duplicate boxes | Matcher consistency, unmatched supervision, denoising attention leakage |
| NaNs | GIoU inputs, degenerate quad transforms, empty masks, precision, normalization |

## Reproducibility

Record source revisions, dataset release identifiers, image and annotation hashes, split manifests, vocabulary version, config, seed, hardware, software versions, optimizer steps, and checkpoint hash. Resume with optimizer, scheduler, scaler, random states, and sampler position when exact continuation is required.
