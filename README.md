# ViT-DETR ALPR

A research proposal for multi-plate automatic license plate recognition using a ViT backbone, 16 learned instance queries, a DETR-style detector, and a shared text decoder.

**Status:** the first formal run is active: **20,000 steps, batch size 32, 252,154 training images**. Model, data preparation, training, evaluation, inference, and invariant checks are implemented. Final evaluation results are pending. See [implementation and local operation](docs/implementation.md) and [dataset audit](docs/data-audit.md) for commands and actual data decisions.

## Recommended first experiment

Use a pretrained ViT with spatial feature maps, a six-layer multi-scale deformable detection decoder with 16 learned content queries and learned reference boxes, box and quadrilateral heads, and a shared autoregressive text decoder over rectified regional features. Train detection and recognition separately before joint fine-tuning.

The 16 queries represent **plate instances**, not character positions. Character decoding uses its own positional embeddings and tokens. The model supports zero to 16 plate instances per forward pass; handling more instances requires an explicit overflow policy.

## Read the proposal

- [Architecture and alternatives](docs/architecture.md)
- [Matching, loss definitions, and query collapse](docs/matching-and-collapse.md)
- [Training curriculum and debugging](docs/training.md)
- [Data contract and pipeline](docs/data-pipeline.md)
- [Dataset evidence and completeness audit](docs/datasets.md)
- [Evaluation and experiment matrix](docs/evaluation.md)
- [Implementation milestones](docs/roadmap.md)
- [Primary references](docs/references.md)
- [Illustrative configuration](configs/proposal.yaml)
- [Executable mixed-data pilot configuration](configs/mixed_pilot.yaml)
- [Implementation and local operation](docs/implementation.md)

## Key decisions

1. Preserve enough spatial detail for small plates; increasing query count cannot recover missing image detail.
2. Use one-to-one Hungarian assignment to supervise instances, with unmatched queries trained as no-object only on images eligible for background supervision.
3. Use the same instance assignment for box, corner, type, and text supervision at the final detection layer.
4. Start with geometric matching. Recognition cost is an optional later ablation, not a dependency of the baseline matcher.
5. Use denoising queries only during training, with attention masks that prevent label leakage into normal queries.
6. Distinguish unreadable text from missing objects. An unreadable plate remains a positive detection target.
7. Treat CRPD as the leading Chinese multi-plate candidate; do not claim that any downloaded release has zero missing labels without auditing it.
8. Keep actual datasets, identifying image samples, credentials, and model artifacts outside Git.

## Repository language

Documentation, filenames, configuration keys, code comments, commit messages, and future issue/PR text must be English. Native-script plate characters may appear only where required as machine-readable vocabulary or annotation data; explanations and identifiers remain English. This initial proposal uses ASCII placeholder transcriptions.

## Open decisions

Target geography, deployment hardware, latency budget, smallest expected plate size, camera resolution, dataset access, and the maximum real scene count need confirmation before fixing a production configuration. These do not prevent reviewing this design.
