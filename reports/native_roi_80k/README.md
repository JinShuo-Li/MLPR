# Native-resolution recognition continuation

The existing 80,000-update augmentation phase is continued at its **original global step**, physical batch size **32**, and original schedule endpoint **80,000**. This is an implementation transition, not an ablation study. No manual mining, pseudo-labeling, or change to non-exhaustive source supervision is introduced.

## Implemented recognition path

The detector still processes a globally letterboxed image. Training retains the paired native RGB scene after geometry and appearance augmentation, before global resizing. At inference, the original RGB photograph is retained. Predicted normalized corners are mapped back with the exact inverse rounded-letterbox factors. OpenCV applies a projective warp into a **64x256 RGB crop**. Neither GT corners nor GT text are used for inference crops. Invalid predicted quadrilaterals receive an empty region, never a GT fallback.

A small native encoder is initialized from copies of the existing stride-4 detail layers and recognition projection, preserving pretrained detector/decoder weights. Its 16x64 feature grid supports visual province attention. A pooled 8x32 representation is added to the existing regional OCR memory. Its learned sigmoid gate is multiplied by a **500-update transition ramp**, initially zero. The native branch therefore learns to contribute without abruptly replacing the trained global recognition path. Variable training region counts are padded in chunks of 64; the encoder uses GroupNorm, so padding does not introduce batch-statistic contamination. Native convolutions avoid repeated variable-shape cuDNN autotuning.

The **31-class province head** attention-pools native visual features plus spatial position. It receives no instance-query embedding and no transcript input. Its cross-entropy coefficient is **0.3**. During training and deployment, a coefficient-**0.25**, ramped, centered log-probability bias is added to the first-character logits. Uniform province predictions produce zero bias; the head does not forcibly replace the decoded character. The existing autoregressive token weights remain **2.0 for the Chinese first character** and **1.5 for `1`/`7`**, with the existing small digit contrast loss.

The implemented model has **34,572,057 parameters**, versus 34,474,935 before the transition. The bounded detector-corner parameterization is unchanged; changing that structure was not part of the accepted revision. Its geometric limitations remain a known issue.

## Issuing-authority O support

The [official standards registry](https://std.samr.gov.cn/hb/search/stdHBDetailed?id=8B1827F150C5BB19E05397BE0A0AB44A) lists **GA 36-2018** as current. Section 5.9 excludes `I` and `O` from serial coding, whereas normative Appendix A, Table A.1, explicitly lists issuing-authority code `O` and describes its institutional scope. The [standard text, printed page 44 / PDF page 48](https://upload.wikimedia.org/wikipedia/commons/0/00/GA_36-2018.pdf#page=48) therefore does not support treating every occurrence of `O` as invalid. Local cancellation/issuance policy and individual registration validity are separate questions; this model does not adjudicate them.

The vocabulary appends **one O token**, retaining every previous token ID. Decoder logits allow it only in the **second character position**, never in the serial. No frozen label is changed to zero or removed from evaluation. Existing source records masked as unreadable are not automatically unmasked. To provide explicit glyph supervision without manual review or uncertain relabeling, 5% of instances in existing procedural compositions may use rendered province+O+five-digit strings. Their identity strings are checked against all readable frozen validation identities with a one-edit exclusion buffer; all-zero serials are rejected. These are synthetic glyph examples, not claims that a generated registration is issued or valid. Procedural scene probability remains 0.15, and non-exhaustive real-scene masks remain unchanged.

## Checkpoint and optimizer preservation

The previous trainer was stopped immediately after its atomic **step-4,000** checkpoint. The complete pre-transition snapshots, metadata, and source configuration are preserved under `runs/augmentation_80k/native_transition_step_004000/`.

Migration restores all existing model tensors and **452 existing Adam parameter states**, including moment estimates and step counters. The three expanded token tensors preserve old rows and receive zero new-row optimizer moments. The O row starts from the zero glyph representation with a reduced output bias. The **25 new trainable parameter tensors** start with fresh Adam state; their learning rates warm up over 500 updates while existing groups retain their original cosine schedule. Named optimizer groups are recorded so subsequent ordinary resumes retain their grouping and warmup origin.

The physical-batch-32 functional continuation advanced **4,000 to 4,020**, saved a full resumable checkpoint, passed finite loss/gradient checks, and stayed within **22.66 GiB peak allocated tensor memory**. Those 20 optimizer updates are retained as part of training, not discarded as a separate experiment. Its startup-inclusive timing is not a steady-state latency measurement. Thirty-five repository tests cover legacy behavior, inverse geometry and batch correspondence, province gradients/bias, O-position restriction, identity exclusion, and old-moment/vocabulary migration. Native crop previews from all five sources were inspected locally.

Continuation command:

```bash
conda activate lpr
python -m lpr.train --config configs/native_roi_80k.yaml \
  --resume runs/native_roi_transition_check/last.pt
```

The run stays at `runs/augmentation_80k/`; TensorBoard stays on **6006** and the step counter continues above 4,020. New full-model validation uses tag `independent_core_native_roi` to distinguish the changed recognition path from earlier curves. The fixed 0.8 threshold, two detector scales, beam width 3, immutable validation membership, and 80,000-step endpoint are preserved. Reported subsequent checkpoints contain the native path and their vocabulary/model config. No performance gain for the new branch is claimed before the corresponding validation is measured.
