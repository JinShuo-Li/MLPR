# Fixed-checkpoint component analysis

All five configurations use the exact frozen `id_test_1000_v1` membership,
annotations, one-to-one matching, and confidence threshold 0.8. Checkpoint:
continuation step 33,000, or cumulative update 53,000 in the 100k staged schedule.
The full and single-scale rows reuse previously recorded predictions; the other
three are newly evaluated over all 1,000 images. No weights, training settings,
annotations, or TensorBoard logs were changed.

| Configuration | E2E F1 | Complete-scene success | Localized OCR exact |
| --- | ---: | ---: | ---: |
| Complete model | 94.79% | 93.80% | 95.96% |
| 512 scale only | 94.15% | 93.50% | 94.94% |
| Greedy decoder | 94.83% | 93.80% | 96.05% |
| Province bias removed | 94.69% | 93.80% | 95.86% |
| Native feature fusion removed | 86.52% | 85.50% | 88.40% |

The single-scale row removes cross-scale fusion. Greedy changes beam width from
three to one at both scales. Removing province bias disables only the additive
first-token cue, retaining the native features and classifier. Removing native
fusion sets its gate to zero, retaining the visual province predictions and
validity masks; it does not substitute a separately trained global-only model.

The observed native-fusion decrease is 8.27 F1 points, the scale difference is
0.64, and the province-bias difference is 0.10. Greedy is marginally better in F1
while scene success is unchanged. No threshold is retuned and no variant replaces
the predefined complete-model protocol. These interventions characterize the
trained inference system, not the benefit of an independently retrained design.

`results.json` contains complete aggregate scores, source breakdowns, checkpoint
hash, and the frozen manifest fingerprint. Private run:
`data/audits/paper_ablations_step033000_20261115_034341/`, including predictions
for both scales, fused predictions, and completion receipt. Outcome-selected
publication examples remain explicitly identified as qualitative selections.

```bash
python -m tools.evaluate_paper_ablations \
  --checkpoint data/audits/external_sample_1000_seed20261115_step033000_20261115_021850/model_snapshot.pt \
  --reference-run data/audits/id_sample_1000_seed20261115_step033000_20261115_025238
```
