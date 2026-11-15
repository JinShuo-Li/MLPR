# Repository Instructions

- Write all documentation, comments, identifiers, issue/PR prose, and commit messages in English.
- Preserve domain-required plate symbols only as machine-readable vocabulary or annotation data.
- Distinguish proposals from implemented behavior and measured results.
- Keep raw datasets, credentials, identifying examples, and large training artifacts outside Git.
- Do not claim exhaustive multi-plate annotations without stating the coverage policy and audit evidence.
- Preserve instance correspondence across boxes, corners, text, transformations, and matching.
- Handle unreadable plates, ignored regions, empty scenes, and query-capacity overflow explicitly.
- Do not report ground-truth-region OCR performance as full-image end-to-end performance.
- Use `configs/benchmarks/id_test_1000_v1.json` for fixed ID-1000 baseline and stage comparisons. Preserve its exact image membership, order, and labels; never resample it or use it for training or threshold selection. Restore its private manifest with `python -m tools.restore_id_benchmark`.
