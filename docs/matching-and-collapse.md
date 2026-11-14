# Matching and Query Collapse

## What matching can guarantee

Hungarian matching guarantees a minimum-cost one-to-one assignment for the current cost matrix when target count does not exceed query capacity. It does not guarantee correct physical localization, correct text, stable query identities across images, or successful optimization.

An instance query has no permanent GT index. Query 3 may recognize different plates in different images. Requiring every query to receive the same number of positives is unnecessary and can harm useful specialization.

The original [DETR paper](https://arxiv.org/abs/2005.12872) establishes the set-prediction formulation used here.

## Baseline matching cost

For prediction i and GT instance j:

```text
C[i,j] =
    a_cls * (-p_i(plate))
  + a_box * L1(box_i, box_j)
  + a_iou * (1 - GIoU(box_i, box_j))
  + a_corner * mean_abs(corners_i - corners_j)
```

Coordinates are normalized consistently. The classifier is a two-class softmax head. For this head, minus foreground probability is the initial class matching cost; do not switch to a focal-loss classification head without updating matcher semantics.

Start with cost weights 1, 5, 2, and 2. These are independent of optimization loss weights even if initial numbers match. Inspect the magnitude of every term. Disable the corner cost for an image if its annotation source lacks trusted corners; imputed axis-aligned corners must not be treated as real perspective labels.

Compute the cost matrix outside autograd and solve the rectangular assignment. Compute differentiable losses after selecting the pairs. A single final-layer assignment is reused across that layer's box, corner, type, and text heads. Auxiliary detection layers may compute their own geometric assignments; they must not independently assign OCR labels.

For images with no GT, skip the matcher and apply only eligible no-object supervision. For images exceeding capacity, execute the overflow policy before matching.

## Loss

```text
L =
    L_class
  + 5 * L_box
  + 2 * L_giou
  + 2 * L_corner
  + lambda_text(t) * L_text
  + lambda_type * L_type
  + L_aux_detection
  + lambda_dn * L_denoising
```

Unmatched normal queries receive no-object classification only, subject to annotation completeness and ignore rules. Matched queries receive positive classification and valid regression losses. OCR is applied only to matched, readable, supported instances with valid transcription masks.

For the initial softmax classifier, use no-object weight 0.1 and tune on precision/recall curves. Do not remove no-object supervision: that leaves duplicate detections weakly constrained. A very large background contribution can produce an all-background solution.

Normalize classification by contributing weighted queries and regression by globally aggregated valid positive counts, clamped to avoid division by zero. Normalize text first by valid tokens per plate and then by valid plates. Handle distributed training and batches without positives or readable text explicitly.

## Optional recognition-aware matching

Default: geometry-only matching. This keeps a noisy early OCR branch from assigning a query to a distant plate solely because its transcription is easier.

A later experiment can add a small, length-normalized text negative log-likelihood for geometrically plausible pairs. For an autoregressive decoder this requires candidate-conditioned scoring for each relevant query/GT transcript, not merely taking the loss from the already-selected match. Decode each candidate using the query's predicted region; using a GT-region crop for every candidate would contaminate the matching experiment.

Keep the geometric baseline and compare crowded-scene assignment quality, runtime, and end-to-end recall. Identical transcriptions are valid and must not merge two physical objects. A hard IoU gate at initialization can leave every candidate invalid, so do not use one in the baseline matcher.

## Three different failure modes

| Symptom | Interpretation | Main checks and interventions |
| --- | --- | --- |
| Several confident queries predict the same plate | Duplicate-instance collapse | One-to-one labels, unmatched-query classification, complete annotations, denoising masks, real multi-plate training |
| Most queries predict no-object and recall is low | Background collapse | Class weighting, target validity, gradient flow, matcher costs, input detail, initialization |
| Only a few query indices receive positives | May be normal on single-plate data; problematic only with capacity/recall failures | Multi-plate distribution, count-bucket recall, per-query assignment statistics |

Similar query embedding cosine scores or similar attention maps alone do not establish collapse.

## Prevention strategy

1. Independently initialize query embeddings and spatial references. Identical content tensors are acceptable only when some other query-specific signal breaks symmetry; the baseline avoids this ambiguity.
2. Use one-to-one assignment and background supervision on verified complete scenes.
3. Include real double- and multi-plate scenes early, rather than relying entirely on single-plate pretraining.
4. Add auxiliary detection supervision at intermediate decoder layers.
5. Keep decoder self-attention and useful spatial references.
6. Add DN-style training after the baseline matcher passes overfit checks.
7. Gradually introduce recognition and predicted crops so OCR noise does not dominate early localization.
8. Evaluate missed annotations before assuming model optimization caused the failure.

[DN-DETR](https://arxiv.org/abs/2203.01305) motivates denoising through early matching instability. [DINO](https://arxiv.org/abs/2203.03605) extends this direction with contrastive denoising and improved anchor/query initialization. These methods motivate the proposal; borrowing only their denoising component does not make this implementation the complete DINO detector.

## Denoising implementation contract

Generate noisy GT-conditioned reference boxes and a plate label embedding. Use an explicit positive/negative denoising construction if adopting contrastive denoising. Supervise reconstruction through known GT correspondence rather than Hungarian matching.

Normal queries must not attend to denoising tokens containing GT information. Separate denoising groups according to the chosen reference implementation; declare mask direction explicitly in code and test it. Remove all denoising tokens and GT inputs during inference.

A single foreground class limits the value of label corruption; geometry and background negatives remain useful. OCR denoising is deferred until there is evidence it is needed.

## What to avoid initially

Do not force all 16 queries to be foreground, impose equal per-query utilization, or repel every pair of predicted boxes. Real plates can be close or overlapping, and sparse images naturally leave slots unused. Do not use NMS as the primary training repair; measure duplicates before any optional deployment suppression.

## Monitoring

On a fixed validation panel, log per-query positive assignment counts, foreground score distributions, predicted versus GT counts, pairwise IoU of confident predictions, duplicate assignments to the same GT under an evaluation-only rule, matched IoU, and recall by plate count and size.

For matching stability, compare the query assigned to each GT on the same unaugmented images across checkpoints. Changes early in training are expected; interpret changes together with localization error. Attention visualizations are secondary evidence.

## Required implementation checks

Use a tiny verified dataset containing zero, one, two, and crowded plate scenes. Overfit detection before full training. Check that reordering GT entries preserves total set loss within tolerance, that two spatially distinct identical-text plates receive distinct matched queries, that unmatched queries never receive OCR labels, and that masked unreadable text contributes no token loss. Inspect decoded outputs and coordinate overlays, not just scalar loss.
