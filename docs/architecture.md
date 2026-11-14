# Architecture

## Task definition

Input: a full traffic image. Output: an unordered set of plate predictions, each containing presence confidence, axis-aligned box, ordered quadrilateral, optional layout/type, decoded text, and text confidence. Detection confidence and text confidence remain separate; a visible unreadable plate is still a detection.

Assume the first target domain is mainland Chinese plates, including ordinary seven-character, new-energy eight-character, and supported special/double-line formats. Build the vocabulary from an explicit domain policy and approved training metadata, not from test labels. Do not hard-code recognition to seven characters.

## Forward path

```mermaid
flowchart TD
    A[Full image and valid-pixel mask] --> B[Pretrained ViT spatial features]
    B --> C[Feature projection and spatial pyramid]
    C --> D[Deformable detection decoder]
    Q[16 learned content queries and reference boxes] --> D
    D --> E[Presence, box, corners, layout heads]
    E --> F[Rectified regional feature sampling]
    C --> F
    D --> G[Instance conditioning]
    F --> H[Shared text decoder]
    G --> H
    H --> I[Per-instance text and confidence]
```

The regional sampler and text decoder are trained as part of the model. Whether text gradients reach predicted coordinates depends on the sampler and detach policy; this must be verified rather than inferred from the word “end-to-end.”

## ViT and spatial detail

Retain spatial patch features and explicit two-dimensional positional information; a pooled CLS token is insufficient. Use pretrained weights, interpolate positional embeddings consistently with the image grid, and propagate padding masks.

A plate that is 12 pixels high after resizing spans less than one ViT/16 patch vertically. This is a warning about localization and text detail, not a theorem that recognition is impossible. Upsampling the resulting features does not recreate lost visual detail.

Candidate implementations:

| Variant | Purpose | Limitation |
| --- | --- | --- |
| Plain pretrained ViT/16 plus pyramid derived from its token map | Minimal faithful baseline | Derived high-resolution levels do not contain independent fine detail |
| ViT with a native finer patch grid | Test whether input detail is the bottleneck | Token count and attention cost increase |
| ViT with spatial adapter / shallow image-detail branch | Recommended practical variant for small plates | Adds components beyond a strict plain-ViT backbone |
| Hierarchical/windowed ViT | Control attention cost at larger resolutions | Changes the backbone family |
| Full-resolution image crop plus a small OCR encoder | Strong diagnostic/control | Adds a second image feature extraction path |

The proposal configuration assumes an adapter capable of providing genuine stride-8 detail. A plain ViT/16 implementation must explicitly override that assumption. Start by measuring plate sizes after preprocessing and profile candidate backbones before selecting one.

Use aspect-preserving resizing with a maximum long edge and padding. A short-edge target of 960 and long-edge cap of 1600 are initial profiling settings, not hardware guarantees. A vanilla global-attention ViT at this resolution may be expensive even with only 16 detection queries.

## Instance detection decoder

Start with six decoder layers, hidden dimension 256, eight heads, and multi-scale deformable cross-attention. Retain self-attention between instance queries and iterative box refinement.

Use 16 independently initialized learned content embeddings, plus 16 learned four-dimensional reference boxes. A jittered 4-by-4 reference-center grid is an initialization experiment; it does not impose permanent cells or query identities. Scale priors should reflect training statistics and still permit refinement.

Per instance, predict:

- Plate versus no-object logits.
- Normalized box center, width, and height.
- Four ordered image-space corners.
- Optional layout/type logits and auxiliary legibility output.

Use box GIoU for axis-aligned boxes; do not describe this as polygon GIoU. Derive the target box from the quadrilateral where appropriate. Corner order must follow the dataset's actual convention and plate reading orientation, verified with overlays. Independently sorting points by x/y can corrupt strongly rotated plates.

Deformable attention is motivated by small-object and convergence results in the original [Deformable DETR paper](https://arxiv.org/abs/2010.04159). This does not establish an ALPR accuracy improvement without experiments.

## Recognition decoder

Do not require a single 256-dimensional instance vector to retain all character evidence. For each instance, sample a rectified regional feature grid, initially 8 by 32 cells, with a valid-sample mask and two-dimensional positions. Condition a shared text decoder on this grid and the corresponding instance embedding.

Start with a four-layer autoregressive decoder, hidden dimension 256, eight heads, teacher forcing during training, and greedy decoding during evaluation. Use BOS, EOS, and PAD, plus the domain vocabulary. Set an initial maximum content length of 16, independent of the 16 instance queries. Flag length-limit hits instead of silently truncating labels.

Flatten positive plate instances into a regional batch during training. At inference, decode only queries exceeding the validation-selected presence threshold. Avoid cross-instance token attention; one plate's teacher-forced tokens must not leak into another plate's prediction.

For double-line plates, retain a two-dimensional regional grid and decode in the documented reading order. A single-line CTC head is a useful baseline, but handling double-line layouts requires an explicit ordering/rectification strategy.

## Localization-to-recognition curriculum

1. Pretrain OCR using ground-truth regions.
2. Introduce jittered ground-truth regions to model localization errors.
3. Train on regions predicted by matched detection queries.
4. Fine-tune with the deployment sampling path.

For an implementable initial schedule, choose GT/jittered versus predicted regions at the image level and anneal the GT path probability from 1 to 0. An assignment ties the selected region and text to the same GT instance. Start with predicted coordinates detached from text gradients; later test coordinate gradients with a differentiable grid sampler.

GT-region recognition is an upper-bound diagnostic and pretraining tool, never the end-to-end test protocol.

## Query capacity

The system can emit at most 16 instances. Measure the entire plate-count distribution before accepting that cap. For images with more than 16 eligible objects, increase capacity or use annotated tiles with an explicit merge policy. Never drop overflow GT and then penalize its detections as background. Training-time denoising queries are extra slots and do not increase inference capacity.
