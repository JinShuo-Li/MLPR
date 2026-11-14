# Implementation Roadmap

## M0: freeze the data contract

Deliver source adapters, annotation schema checks, visual overlays, coverage reports, official/strict split manifests, vocabulary, and an overflow policy.

Exit condition: a manually reviewed evaluation panel and a reproducible conversion report exist.

## M1: establish diagnostics

Build a standalone GT-region OCR control and a detector-only implementation. Add meaningful checks for set permutation invariance, positive/unmatched masks, coordinate transforms, partial text, and empty batches.

Exit condition: the tiny verified dataset is learnable, and failures can be separated into localization and recognition.

## M2: connect the proposed model

Implement 16 learned instance queries with spatial references, detection/corner heads, regional sampling, shared text decoding, and a single final instance assignment.

Exit condition: full-image inference emits variable-size prediction sets without GT inputs, with end-to-end validation.

## M3: stabilize and compare

Introduce high-resolution features, denoising, and the predicted-region curriculum one at a time. Run controlled ablations and inspect crowded/low-resolution strata.

Exit condition: improvements are measured against the baseline, including costs and regressions.

## M4: deployment decision

Profile actual hardware, calibrate thresholds, examine unreadable outputs, choose the capacity/tiling policy, and package inference only after requirements are specified.

Exit condition: a model card reports supported domains, dataset provenance, split policy, measured quality, runtime, and known limitations.

## Risks and decisions

- Missing full-scene annotations can suppress correct detections.
- High-resolution ViT cost may dominate the small query decoder.
- OCR can exploit plate-format priors while ignoring image evidence.
- Small multi-plate subsets can overfit even when oversampled.
- GT crops can conceal weak predicted-corner geometry.
- Sixteen queries impose an absolute per-forward-pass output limit.
- Dataset availability and terms can constrain the training plan.

## Language policy

All prose, identifiers, comments, configuration descriptions, issues, and commit messages must be English. Data vocabularies may contain domain-required script symbols; these are model data, not alternate-language documentation.

## Current status

The model, data pipeline, grouped project split, loss/matching logic, training, evaluation, inference, and invariant checks are implemented. The first 20,000-step run is active on the local GPU with batch size 32. Final evaluation and deployment-quality assessment remain pending. See implementation and data-audit documents for measured evidence and current limitations.
