# External crop evaluation

## Source and scope

[Chinese license plate recognition upload](https://huggingface.co/datasets/richjjj/chinese_license_plate_rec)
provides 10,701 upstream train crops and 1,889 upstream validation crops in its
2025 root LMDB directories. All 12,590 images are retained; older and synthetic
subdirectories are excluded. Neither upstream partition has trained the model.
The project designates this collection **OOD-Crop**, as authorized by the user.
This designation does not certify camera, vehicle, or pretraining independence.

The collection contains 3,531 distinct plate strings. Zhejiang accounts for
11,861 images (94.21%). Upstream train and validation share 1,017 strings;
those partitions must not be treated as identity-disjoint if later fine-tuning.
Known baseline train, validation-pool, and test-pool comparisons found zero
exact byte-hash or label-string overlap. These checks do not exclude visual
near-duplicates or shared identities hidden by annotation errors.

A fresh full-file audit decoded all images and found 12,590 distinct byte hashes
and decoded RGB images, with no identical-pixel/conflicting-label groups.
A fresh visual inspection covered 94 distinct crops, including random images,
additional minority provinces, and model failures. No clear transcription error
was found in this sample; this is not exhaustive annotation certification.
See [quality audit](../reports/crop_quality/README.md).

## Metrics

Each image contains one supplied plate crop and a source transcription. The input
extent is not annotated physical plate geometry. Report the top accepted full
string, character error rate, missing outputs, extra outputs, and identity/province
macro averages. Missing predictions count as failures. Ground truth scores the
result and never selects among candidate predictions. These numbers do not
measure full-scene detection or multi-plate E2E accuracy.

[The frozen phase-step-33,000 subset](../reports/external_stage_sample_step33000/README.md)
contains 934 images and scores 759/934 = 81.26% top-1 exact accuracy using
predicted native-pixel regions, two scales (512 x 896 and 768 x 1344), beam 3,
and threshold 0.8. Its original membership remains frozen. Replay the saved
crop selection rather than assuming a fresh seed-only sample reproduces it.

The historical baseline-step-15,000 evaluation used threshold 0.5 on all 12,590
images. Its unchanged scene pipeline failed on crop inputs. A separately labeled
post-hoc provided-region diagnostic changed scale/context and instance conditioning;
it is not E2E and does not replace that pipeline result.

## Reproduction

Install `requirements-training.txt` in the `lpr` environment and put LMDBs under
`data/raw/finetune_sources/chinese_rec_2025/{train,val}`.

```bash
python -m tools.prepare_external_evaluation
python -m tools.evaluate_external --batch-size 4 --region-batch-size 32
python -m tools.summarize_external_evaluation
```

Preparation preserves source image bytes and includes every crop without blur,
confidence, or difficulty filtering. Do not rewrite extracted inputs during an
active evaluation. Cached predictions require matching checkpoint, manifest,
and semantic-protocol fingerprints. Resource batch sizes do not alter that key.
Raw images, manifests, identifying predictions, and weights remain outside Git.
The publisher writes aggregate reports without TensorBoard events.

For a new seeded crop-only sample with current native-ROI weights:

```bash
python -m tools.evaluate_external_sample --count 1000 --seed 20261115
```

To replay the exact historical crop subset, pass `--sample-manifest` using the
private crop selection in the stage report receipt, plus its frozen checkpoint.
The evaluator checks selected records against the canonical manifest, verifies
image hashes and dimensions, snapshots weights, and writes no TensorBoard events.

## Validation distinction

The earlier reviewed 105-image monitoring pool was reused for protocol selection
and later found to contain transcription errors and training identity overlap.
It is not an independent benchmark. The separately frozen reviewed validation
set and the external crop collection have different annotation and input scopes.
