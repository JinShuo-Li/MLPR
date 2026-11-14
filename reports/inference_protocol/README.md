# Measured Inference Protocol Comparisons

All comparisons use the same frozen 105-image reviewed validation pool (138 detection targets, 132 readable targets). No training/test samples or GT text lexicon are used by inference. These are validation measurements used for protocol selection, not an independent test benchmark. All raw identifying predictions remain ignored local artifacts.

## Step-4000 selection

Checkpoint weights are frozen throughout the comparison. The concurrent batch-32 training process continues separately. The batch-1 greedy control differs slightly from the historical batch-8 result due to floating-point execution: 41.75% versus 42.28% E2E F1. The appropriate control below is the measured batch-1 result.

Raw F1 uses detection-only score and threshold 0.90. Balanced F1 selects a score weight and threshold subject to detection recall at least 97% and scene success at least the greedy control's 47.62%. Within those constraints, E2E F1 is maximized, with scene success as tie-breaker. The JSON `calibrated` field records unconstrained maximum-F1 selection for transparency; settings that obtain higher F1 by sacrificing detection recall are not deployed.

| Variant | Raw E2E F1 | Balanced E2E F1 | Balanced scene success | Balanced detection recall |
| --- | ---: | ---: | ---: | ---: |
| greedy_512 | 41.75% | 46.10% | 49.52% | 98.55% |
| beam3_512 | 45.12% | 51.15% | 53.33% | 97.10% |
| beam3_margin_512 | 38.38% | 43.51% | 47.62% | 97.10% |
| beam3_crops_512 | 43.10% | 48.67% | 51.43% | 97.83% |
| beam3_768 | 52.45% | 56.60% | 51.43% | 97.10% |
| ensemble_beam3_512_768 | 55.24% | 64.23% | 59.05% | 100.00% |

The selected protocol uses original-image scales 512 by 896 and 768 by 1344, beam width 3, unchanged predicted quadrilateral crops, and one-to-one predicted-box association across scales at IoU 0.5. It selects the higher-confidence transcription per association and maximum detection confidence, then thresholds detection confidence times OCR confidence at 0.5. Unmatched candidates are retained until thresholding. OCR confidence is a geometric mean of token probabilities including EOS, not a calibrated whole-string correctness probability. No plate-format grammar, GT plate count, GT crop, or GT-assisted cross-scale matching is used. A tested 8% crop expansion did not improve the selected result.

## Step-5000 fixed-parameter comparison

The step-4000 protocol and threshold are fixed; neither is retuned at step 5000. Both rows below use the same step-5000 model weights and input images.

| Metric | Greedy control | Selected multiscale protocol |
| --- | ---: | ---: |
| E2E precision | 46.00% | 64.75% |
| E2E recall | 52.27% | 68.18% |
| E2E F1 | 48.94% | 66.42% |
| Full-scene success | 53.33% | 62.86% |
| Detection recall | 99.28% | 100.00% |
| Pool evaluation wall time during training | 11.15 s | 21.41 s |
| Peak reserved CUDA allocator memory | 0.40 GiB | 0.74 GiB |

Reserved allocator memory excludes CUDA context/driver overhead. The inference process limits its CUDA allocator to 12% of device capacity (about 3.8 GiB). These wall times include loading and concurrent-training contention; they are not isolated deployment latency. The enhanced protocol costs about twice the measured evaluation time. The training batch size, training image size, optimizer, weights, and step counter are unchanged.

## Active integration

`tools/watch_inference.py` evaluates new checkpoints in a separate process and records `validation_inference_control/` and `validation_multiscale_fixed/` on the existing TensorBoard server at port 6006. Historical `validation_reviewed/` remains the original in-process protocol. Training is not restarted. The final validation/test/export workflow uses the selected protocol from the run directory and recalibrates only its threshold on validation with the detection-recall floor; that threshold is then fixed for test and included in the export.

`configs/inference_reviewed.json` is the reproducible selected configuration. `tools/compare_inference.py` reproduces the selection from a frozen local checkpoint. The reviewed pool is small and reused for selection and monitoring, so these improvements require confirmation on independently reviewed holdout data before broader claims. Source coverage and plate-count mixtures differ across images; report both E2E F1 and scene success.

## Warm single-image latency

A direct batch-1 runner reads each original image once, prepares both scales, performs beam-3 recognition, associates scale predictions, and applies the fixed score threshold. It does not run evaluation metrics or construct DataLoader workers. Measurements use the frozen step-4000 model and five source-stratified images, including single- and multi-plate scenes. These are small-sample wall-clock measurements on the active training machine, not isolated hardware benchmarks. Model construction/loading and the first inference call are measured separately and excluded from warm statistics.

| Device | Precision / CPU threads | Warm median | Warm P90 | Measured range |
| --- | --- | ---: | ---: | ---: |
| RTX 4080 SUPER, shared with active training | BF16 autocast / 2 threads | 297 ms | 404 ms | 139–564 ms |
| Xeon Platinum 8352V, shared CPU host | FP32 / 8 threads | 1767 ms | 2142 ms | 1279–2159 ms |

GPU measurements contain 15 runs (5 images, 3 repeats); CPU measurements contain 10 runs (5 images, 2 repeats). Part of the GPU measurement overlaps the CPU benchmark as well as training, so host contention also contributes. CPU inference allocates no GPU model or tensors. Warm filesystem caching, the source image dimensions, predicted candidate count, and variable EOS termination affect latency. Process startup and Python imports are outside the model-load timer. No claim is made about isolated GPU latency or optimized INT8 CPU deployment.

Reproduce with `python tools/benchmark_single_image.py --device cuda --threads 2 --repeats 3` or `python tools/benchmark_single_image.py --device cpu --threads 8 --repeats 2`. The JSON files retain per-run timing without image paths or plate strings.
