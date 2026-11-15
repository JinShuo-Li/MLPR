# Frozen OOD-Crop subset at phase step 33,000

This report retains the exact 934-image crop subset frozen before scoring.
Its membership and predictions are unchanged; it is not a newly drawn sample.
Reproduction requires the saved crop selection, rather than seed-only resampling.
The parent collection is the 12,590-image provided-crop dataset designated
**OOD-Crop** by the project.

A fixed checkpoint was evaluated without weight updates, outcome filtering,
threshold calibration, or TensorBoard events. Training continued independently.
Inference uses two scales (512 x 896 and 768 x 1344), beam 3, native RGB predicted
regions, threshold 0.8, image batch 1, and regional batch 8. Ground-truth regions
and transcripts are never supplied to the reader. Selected image hashes and
dimensions were verified before inference; all 934 byte hashes are distinct.

| Metric | Result |
| --- | ---: |
| Top accepted full-string accuracy (FAcc) | **759/934 = 81.26%** |
| Top-1 character error rate | **4.34%** |
| Correct text and exactly one accepted output | **76.87%** |
| No accepted output / multiple accepted outputs | **3 / 43 images** |
| Unique readable plate strings | **650** |
| Identity-macro top-1 accuracy | **82.62%** |

There is zero known exact training-image byte overlap and zero known training
transcript overlap. This does not certify camera, vehicle, pretraining, or visual
near-duplicate independence. Of the 934 images, 884 (94.65%) are Zhejiang plates;
this is chiefly an external crop recognition result for that distribution.
Source crop extents are not detection ground truth, so the result is not
full-scene E2E performance. See the [quality audit](../crop_quality/README.md).

`results.json` preserves crop measurements, protocol, checkpoint hash, crop-only
membership fingerprint, and overlap counts. `receipt.json` locates the private
crop selection. Predictions and the frozen model snapshot remain in the same
private artifact directory. The report retains its existing directory name for
stable links. No image, source label, or prediction was altered by this update.

```bash
python -m tools.evaluate_external_sample \
  --sample-manifest data/audits/external_sample_1000_seed20261115_step033000_20261115_021850/crop_2025_all.jsonl \
  --checkpoint data/audits/external_sample_1000_seed20261115_step033000_20261115_021850/model_snapshot.pt
```
