# Public pretrained baselines on frozen ID-1000 v1

The exact 1,000 images previously evaluated with MLPR are now permanently named
`id_test_1000_v1`. Membership, order, image bytes, and labels are unchanged.
There are 1,019 annotated readable plates: 985 images have one target, 11 have
two, and four have three. Sampling seed: 20261115, from the 31,518-image
same-source test pool. This is not a newly sampled or outcome-filtered benchmark.

The [public freeze record](../../configs/benchmarks/id_test_1000_v1.json) and
[ordered image-hash index](../../configs/benchmarks/id_test_1000_v1.image_sha256.txt)
identify the exact selection without publishing images, plate strings, or
identifying source filenames. The full manifest stays locally at
`data/validation/id_test_1000_v1/manifest.jsonl`. Do not train on this set,
resample it, or select thresholds using its labels.

## Results

| System | E2E F1 | Complete-scene success | Localized OCR exact | Detection recall |
| --- | ---: | ---: | ---: | ---: |
| MLPR, phase step 33,000 | 94.79% | 93.80% | 95.96% | 99.51% |
| HyperLPR3 high | 86.35% | 85.00% | 87.78% | 97.94% |
| YOLOv5 + plate OCR | 80.66% | 79.80% | 81.81% | 99.80% |
| YOLOv8 + plate OCR | 74.03% | 73.30% | 74.58% | 99.61% |

All rows use the same annotations and the same one-to-one IoU >= 0.5 matching
and exact full-string scorer. Complete-scene success also requires no extra
predictions. Localized OCR excludes missed targets, so it is not end-to-end
recognition recall or the provided-crop FAcc metric. No GT crops or strings were
supplied to any predictor.

| Source | Images | MLPR E2E F1 | HyperLPR3 E2E F1 | YOLOv5 E2E F1 | YOLOv8 E2E F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ccpd_base | 624 | 99.36% | 98.56% | 94.82% | 92.64% |
| ccpd_green | 45 | 96.70% | 93.33% | 92.31% | 86.67% |
| ccpd_robustness | 316 | 86.30% | 60.39% | 50.62% | 33.81% |
| crpd_double | 11 | 86.96% | 91.30% | 89.80% | 91.30% |
| crpd_multi | 4 | 88.00% | 80.00% | 78.57% | 84.62% |

CRPD rows have only 11 and four images, respectively, and should not support
precise multi-plate ranking claims. The overall sample is dominated by the two
CCPD sources.

## Baselines and declared inference settings

- [HyperLPR3](https://github.com/szad670401/HyperLPR), Python package 0.1.3:
  official high detector mode at 640 x 640, native perspective crop, decoder,
  and output filtering. The implementation uses objectness filtering at 0.25,
  NMS IoU 0.5, and retains nonempty recognized strings of length at least seven.
  ONNX Runtime 1.23.2 runs on CPU with two intra-op and one inter-op threads.
- [YOLOv5 plate system](https://github.com/we0091234/Chinese_license_plate_detection_recognition),
  commit `670b765c09fff11850a7b1c542787ad66c24ae50`: bundled
  `plate_detect.pt` and `plate_rec_color.pth`, official single-scale img_size=640,
  confidence 0.3, NMS IoU 0.5, predicted-corner perspective rectification,
  official double-layer handling, and CTC OCR. CUDA FP32.
- [YOLOv8 plate system](https://github.com/we0091234/yolov8-plate),
  commit `8470091d9308bdbf63a30638eff0e8132231851e`: bundled
  `yolov8s.pt` and `plate_rec_color.pth`, official single-scale 640 x 640,
  confidence 0.3 and NMS IoU 0.5. The upstream `detect_rec_plate.py` demo uses
  rectangular crops rather than its commented-out perspective-rectification
  path. Official double-layer handling and CTC OCR are retained. CUDA FP32.

The two YOLO systems share the exact same OCR weight file, SHA-256
`786833c12c05aaaabf62db4e1acc94a83f72891c79ad22c1809389b26d802187`.
They are detector/crop-pipeline alternatives, not independent recognition models.
All model-file hashes are recorded in each aggregate JSON report.

MLPR retains its existing two-scale 512 x 896 / 768 x 1344, beam-3,
native-ROI protocol at joint threshold 0.8 and phase step 33,000. These are
comparisons of declared off-the-shelf operating points with different inference
budgets, not equal-compute or controlled same-data training experiments.
Baseline confidence scores have different meanings, so MLPR's threshold is not
imposed on their outputs. Every output accepted by each official baseline
pipeline is scored, without additional tuning or text substitutions. AP is
omitted from baseline comparisons because official output filtering truncates
their candidate lists differently.

## Integrity and adapter checks

Each run verifies the frozen manifest and ordered hash index, then checks every
image's SHA-256, decoded dimensions, and retained sample position. Projected GT
boxes and labels match all 1,019 targets from the original MLPR evaluation.
Baseline original-pixel boxes are mapped onto the same rounded, bottom/right-
padded canvas, with no changes to predicted geometry or text.

The isolated baseline environment inherits the training environment's libraries
without modifying that environment. Compatibility adjustments load trusted
legacy full-model PyTorch checkpoints and avoid unused Ultralytics Explorer/CLI
imports; the pinned fork's inference and model submodules remain in use.
HyperLPR3 thread limits change resource use, not its graph or preprocessing.

HyperLPR3 and YOLOv5 each complete with zero runtime exceptions. YOLOv8's official
rectangular-crop path raises one empty-crop OpenCV resize exception. That image
remains in the 1,000-image denominator as a no-output failure; it is not skipped.
The identifying exception record remains private. Eight scenes/crops and outputs
were visually inspected, including random images and failure strata, without
changing labels, thresholds, sample membership, or baseline settings.

Four focused tests passed for coordinate projection, immutable membership,
restoration order, tamper rejection, and existing crop metric/cache behavior.
No TensorBoard events were written. Training continued independently.

## Interpretation limits

Source labels declare partial or target-only coverage and are not manually
certified exhaustive. Legitimate unannotated plates may count as extra outputs.
There is no known exact-byte or readable-string overlap with our training
manifest, but public baseline training images and identities are not fully
specified: overlap with their pretrained weights cannot be excluded or audited.
The ID-1000 scores therefore compare these concrete pretrained systems; they do
not establish an architecture-level or contamination-free leaderboard ranking.
The prior OOD-Crop result measures a different input format and metric.

Timing receipts were collected on a shared machine while training and some
baseline jobs ran concurrently. HyperLPR3 used CPU while YOLO used GPU. These
elapsed times are provenance, not a controlled latency comparison.

## Reproduction

Use the `lpr` environment for shared project code and create an isolated baseline
venv. Public repositories and pretrained weights stay in the ignored data tree.

```bash
python -m tools.restore_id_benchmark
python -m venv --system-site-packages data/baselines/venv
data/baselines/venv/bin/python -m pip install --no-deps -r requirements-baselines.txt

git clone https://github.com/we0091234/Chinese_license_plate_detection_recognition.git data/baselines/yolov5_plate
git -C data/baselines/yolov5_plate checkout 670b765c09fff11850a7b1c542787ad66c24ae50
git clone https://github.com/we0091234/yolov8-plate.git data/baselines/yolov8_plate
git -C data/baselines/yolov8_plate checkout 8470091d9308bdbf63a30638eff0e8132231851e

for baseline in hyperlpr3_high yolov5_plate yolov8_plate; do
  data/baselines/venv/bin/python -m tools.evaluate_pretrained_baseline --baseline "$baseline"
done
```

This is an inference-only installation: the existing headless OpenCV supplies
`cv2`, and HyperLPR3 web-server dependencies are omitted. Consequently,
`pip check` reports those package metadata requirements as unsatisfied; the
three-input smoke checks and all complete inference runs nevertheless execute.

The pinned YOLO repositories bundle their evaluated weights. HyperLPR3 downloads
its official 20230229 model bundle on first import; verify downloaded model hashes
against the aggregate report before interpreting a reproduction as identical.
`summary.json` records run directories and artifact hashes. Full images, labels,
and per-image predictions remain outside Git.
