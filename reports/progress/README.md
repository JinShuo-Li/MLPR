# Active Training Progress

The 20,000-step run is active with physical batch size 32 and 252,154 training images. These are early sanity evaluations, not final validation/test results.

All rows use the fixed 95-image source-stratified preview with 159 labeled plates. The confidence threshold is chosen on this validation preview.

| Step | Predictions | Detection precision | Recall | AP50 | E2E exact-string F1 | Localized character error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 1,422 | 3.59% | 32.08% | 1.17% | 0.00% | 66.04% |
| 500 | 1,347 | 9.73% | 82.39% | 8.60% | 0.00% | 69.83% |
| 1,000 | 745 | 19.19% | 89.94% | 19.92% | 0.00% | 65.45% |
| 1,250 | 395 | 36.71% | 91.19% | 58.04% | 0.00% | 60.66% |

## Diagnosis and correction

At step 500, a matched-query OCR diagnostic found 69.42% character error on GT regions and 69.78% on predicted regions. The teacher-forced token accuracy was 39.83%. Common repeated suffixes showed that the decoder had learned format priors before reliable character reading. GT-region results are a diagnostic, not end-to-end performance.

The same diagnostic found 715 of 1,345 foreground predictions centered in padding. The criterion was corrected to supervise padded regions as known background, even on partially annotated real scenes. Synthetic scenes now preserve source aspect ratios, removing a padding-distribution shortcut.

The correction resumed model, optimizer, and RNG state from checkpoint 1,000 after the initial branch had reached approximately 1,260. Those 260 unsaved updates were recomputed. The target remains 20,000 total optimizer steps on the resumed branch. This was one rollback, not a fresh initialization. The complete console log preserves the event history; scalar points from the replayed range can appear more than once in TensorBoard.

The 1,250 result is after the correction and additional optimization; this is not a controlled causal ablation. Detection improved, while OCR exact recognition remains a real unresolved limitation. Training continues with no further planned restarts.

Numeric snapshots are included beside this file. TensorBoard is served locally on port 6006. Full project validation, held-out test evaluation, checkpoint export, aggregate plots, and GitHub report publication are scheduled automatically after the 20,000-step run. Blurred cases remain in training; unknown transcriptions are masked.
