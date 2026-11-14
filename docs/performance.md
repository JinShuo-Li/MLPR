# Batch-32 Training Smoke Benchmark

Measured locally on 2026-11-14 using a throwaway model. These numbers describe training throughput, not recognition quality or a formal training result.

| Setting or measurement | Value |
| --- | ---: |
| GPU | RTX 4080 SUPER, approximately 32 GiB |
| Physical batch size | 32 |
| Input size | 512 by 896 |
| Precision | BF16 |
| All parameters trainable | Yes |
| Development vocabulary | 67 tokens |
| Model parameters | 34,472,883 |
| Warmup iterations | 3 |
| Measured iterations | 15 |
| Median complete step time | 0.8972 seconds |
| Mean complete step time | 0.8999 seconds |
| Median throughput | 35.67 images per second |
| Peak allocated CUDA memory | 22.58 GiB |
| Peak reserved CUDA memory | 24.11 GiB |
| Readable plate regions in the resident batch | 113 |

The measurement includes the full model, geometric matching, detection losses, two denoising groups, teacher-forced regional OCR, backward propagation, gradient clipping, and a fused AdamW update. A single batch is held in GPU memory to isolate model/optimizer speed. Data loading, evaluation, checkpointing, pretrained-weight downloading, and initial CUDA/kernel setup are excluded.

One utilization snapshot was 54%; it is not a run-average utilization estimate. The benchmark ran concurrently with CPU dataset screening. Further optimization should use actual profiler evidence rather than interpreting memory occupancy as compute utilization.

At this measured rate, 20,000 steps require about five hours of training compute before I/O, evaluation, and checkpoint overhead. Actual mixed-data training throughput will be logged separately.

```bash
python tools/benchmark.py --batch-size 32
```

The local machine-readable result is `runs/benchmark32.json`. It is excluded from Git along with other run artifacts. No benchmark weights are used to initialize the formal run.
