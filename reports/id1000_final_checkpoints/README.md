# Final ID-1000 checkpoint evaluation

The two full checkpoints are archived in the private
[MLPR Hub repository](https://huggingface.co/jinshuoli/MLPR) before evaluation:

- `best.pt`: continuation step 68,000, cumulative update 88,000.
- `latest.pt`: continuation step 80,000, cumulative update 100,000. Its source filename is `last.pt`.

The runner evaluates both sequentially on the same GPU using the immutable
`configs/benchmarks/id_test_1000_v1.json` membership and order. It verifies every
source image and checkpoint SHA-256 before inference. No benchmark membership resampling,
threshold selection, parameter updates, or TensorBoard writes are performed.
Image preprocessing still uses the established two inference scales.

The established protocol uses scales 512 x 896 and 768 x 1344, beam width 3,
zero crop margin, and confidence threshold 0.8. Each checkpoint receives exactly
1,000 images, with source partial/target-only annotation coverage unchanged.

Run artifacts are saved under `data/audits/id1000_final_checkpoints/evaluation/`:

- `best/results.json` and `latest/results.json`: metrics and provenance.
- Each checkpoint subdirectory: per-scale and fused per-image predictions.
- `comparison.json`: accumulated results for direct comparison.
- `COMPLETE.json`: written only after both evaluations finish successfully.

The launcher writes `evaluation.log`, `evaluation.pid`, and `launch.json` into
the archive directory. Launch does not imply completion; these are pending
measurements until the result files are generated. The background runner records
results without interactive monitoring. Raw predictions and checkpoints remain
outside Git. Use `python -m tools.evaluate_id_checkpoints --help` for the runner.
