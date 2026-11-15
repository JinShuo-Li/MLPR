# OOD stage evaluation: 1,000 random images at phase step 33,000

The project designates both external datasets as **OOD**, following the user's evaluation grouping: **OOD-Crop** is the 12,590-image provided-crop collection and **OOD-Scene** is the 900-frame LSV author sample. This stage evaluates their fixed random subsets of 934 and 66 images, respectively. The designation does not change membership, scores, or the recorded overlap-check scope.

A single fixed checkpoint was evaluated without updating weights, filtering outcomes, calibrating thresholds, or writing TensorBoard events. Training continued independently. The sampling seed is **20261115**. Uniform sampling without replacement from the sorted combined 13,490-record external pool selected **66 LSV author-sample frames and 934 provided plate crops**. All 1,000 selected image hashes are unique; their SHA-256 hashes and dimensions were verified before inference. The sample was frozen before scoring.

Inference uses the existing two scales (512x896 and 768x1344), beam width 3, original RGB predicted-region reading, joint confidence, threshold **0.8**, image batch 1, and regional batch 8. No GT regions or transcripts are supplied to the reader. The evaluation process reserved at most 10% of CUDA allocator memory and did not interrupt training.

| Scope | Metric | Result |
| --- | --- | ---: |
| OOD-Crop: 934 images | Top-scoring accepted full-string accuracy (FAcc) | **759/934 = 81.26%** |
| Same crop images | Top-1 character error rate | **4.34%** |
| Same crop images | Correct text and exactly one accepted output | **76.87%** |
| Same crop images | No accepted output / multiple outputs | **3 / 43 images** |
| OOD-Scene: 66 frames, 100 annotated plates | Detection precision / recall | **90.10% / 91.00%** |
| Same scene frames | E2E F1 | **48.76%** |
| Same scene frames | Exact OCR among localized plates | **49/91 = 53.85%** |
| Same scene frames | Complete-scene success | **23/66 = 34.85%** |
| Nonempty scene frames only | Complete-scene success | **15/57 = 26.32%** |

There are 650 unique readable label strings in the crop sample and 23 in the scene sample. The crop identity-macro top-1 accuracy is 82.62%. The LSV frames come from only three sequences and are correlated observations. This is a random subset of the downloaded author sample, not the full LSV release. Its source annotation completeness is not manually certified. Empty scenes remain in the sample and nonempty-scene success is reported separately.

There is **zero known exact training-image byte overlap and zero known training-transcript overlap** for either subset. These checks do not certify camera, vehicle, pretraining, or near-duplicate independence. Source-provided crop boundaries are not verified detection geometry. Crop metrics therefore do not constitute full-scene E2E performance, and no combined accuracy/F1 is formed by mixing the two input types.

The stage result shows a substantial external-scene transcription gap despite high core-validation and supplied-50-image results. Of 100 annotated scene plates, 91 are localized but only 49 are localized and read exactly. This is a useful deployment-facing limitation, not a basis for claiming that remaining recognition errors are merely annotation noise. No training or inference changes were made in response to this sample.

## Subsequent LSV error inspection

The acquired 900-frame author sample has 356 single-plate, 355 multi-plate, and 189 empty frames under source annotations. The evaluated subset has 26 single-plate, 31 multi-plate, and nine empty frames. It is not exclusively multi-plate data. Subset E2E F1 is 44.44% for single-plate frames and 50.68% for multi-plate frames; these groups have different scene conditions and are not a controlled plate-count experiment.

Of 42 localized transcription mismatches, 16 differ only by source `I` versus predicted `1`, involving three repeated vehicle identities. Seven differ only by source `0` versus predicted `D`, involving one repeated identity. Enlarged representative inspections support digit `1` for the former and letter `D` for the latter. Thus source transcription problems depress the raw exact-match score and are amplified by correlated video frames. This representative audit is not a complete manual reannotation; the original labels and reported 48.76% E2E F1 remain unchanged.

Real visual failures also remain: 72 of 91 localized plates are less than 24 pixels tall at the 512-high global input, and inspected examples include blur, truncated plate content, province confusion, and `8`/`B` confusion. Returning to native pixels cannot restore content absent or blurred in the original image. Nine localized mismatches involve the province, seven of them province-only; the domain's problem is not exclusively province recognition. See [aggregate error audit](lsv_error_audit.json); identifying crops stay local.

`results.json` records full aggregate metrics, protocol, checkpoint hash, sampling receipt, source-manifest digests, and overlap counts. `receipt.json` locates the private image-level manifests, predictions, and immutable model-only snapshot. Those identifying artifacts remain outside Git. Reproduce the same selection using `python -m tools.evaluate_external_sample --seed 20261115 --count 1000 --checkpoint <the same frozen checkpoint>`; use the recorded snapshot for exact weight correspondence, since the live last.pt advances.
