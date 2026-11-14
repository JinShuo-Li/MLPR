# Active Run: Early Sanity Evaluation

The 20,000-step run is active with batch size 32 and 252,154 training images. This is an early progress snapshot, not final evaluation.

At step 250, on the fixed 95-image source-stratified validation preview:

| Metric | Measured value |
| --- | ---: |
| Labeled plates | 159 |
| Predictions at validation-selected threshold 0.70 | 1,422 |
| Detection precision | 3.59% |
| Detection recall | 32.08% |
| Detection AP50 | 1.17% |
| End-to-end exact-string F1 | 0.00% |

Objectness is immature: predictions substantially outnumber annotations. This is being monitored alongside query assignment statistics. The backbone was frozen for the first 200 steps, and learning-rate warmup lasts 500 steps. Final accuracy cannot be inferred from this checkpoint.

The numeric snapshot is included beside this file. TensorBoard is served locally on port 6006. Final validation/test evaluation and aggregate reporting are scheduled automatically after training completes. Blurred cases are retained; only invalid/conflicting annotations and unknown text receive the documented handling.
