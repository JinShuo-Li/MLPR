# Training postmortem after 20,000 steps

The run completed its requested 20,000 optimizer steps. Its external performance
does not support the earlier optimistic interpretation of the small monitoring
pool. This audit changes neither weights nor model/training code. Numerical
training completion is not evidence of useful generalization.

## Final-checkpoint verification

The preserved final `last.pt` was evaluated on all supplied benchmark images and
all downloaded LSV-LP author-sample frames. Geometry, scales, beam search, and score
formula are unchanged. Image batch 8 and regional batch 32 were used for resource
efficiency; earlier external evaluations used smaller batches. Small numerical
differences are possible from batching; these are not large enough evidence to
explain the observed domain gap.

| Input and setting | Result |
| --- | --- |
| Supplied 50-image benchmark, threshold 0.5 | 34/50 top-1 exact, 68.00% |
| Same benchmark, threshold 0.8 | 34/50 top-1 exact, 68.00% |
| LSV-LP author sample, threshold 0.5 | Detection precision 41.98%, recall 93.89%, E2E F1 23.70% |
| Same sample, threshold 0.8 | Detection precision 81.91%, recall 84.41%, E2E F1 37.83% |
| LSV nonempty scenes, threshold 0.5 | Full-scene success 7.45% |

The 0.5 setting is the historical fixed protocol. The completed training workflow
selected 0.8 on project validation before this audit; neither threshold was tuned
on these external results. Raising the threshold trades recall for precision and
does not resolve poor localized OCR. On LSV, localized OCR exact accuracy is
40.76% at 0.5 and 45.14% at 0.8, with different accepted-target populations.

LSV numbers cover all 900 frames of the downloaded author sample, not the full
release. Source transcription errors and partial-plate omissions remain. The
50-image benchmark includes 22 byte-identical training images and 23 known
training label strings, so its aggregate is not an independent test score.

The final project test result is E2E F1 80.15% at threshold 0.8 on **1,358**
source-stratified images. Despite the filename `test_full.json`, this is the
prepared `test.jsonl` subset, not all 31,518 images in `test_pool.jsonl`.
It is same-source evaluation with uncertified annotation completeness; it cannot
establish independent-domain accuracy.

## Confirmed data and supervision problems

### Geographic imbalance survives source balancing

Raw readable training annotations include 228,751 Anhui and 8,544 Sichuan plate
instances. The sampler balances source collections, not province or identity.
An analytical expectation accounting for source weights, readable object counts,
and 50% synthetic composition places approximately **44.29%** of readable training
instances in Anhui and **35.37%** in Sichuan, or **79.66% combined**. This is a
sampling expectation, not logged batch telemetry.

The 1,265-image CRPD multi-plate source receives 25% of draws. At nominal
20,000 x 32 exposures, this is about 126 draws per source image before synthetic
variation; a large total corpus therefore does not imply uniformly diverse
training exposure. The original benchmark errors are consistent with this bias:
10 of 17 incorrect step-15,000 transcriptions differ only in the province.
At step 20,000, 11 of 16 incorrect benchmark transcriptions are province-only errors.
The exact causal contribution still requires controlled sampling ablations.

### Real background supervision is missing

All 252,154 original training records carry partial/target-only coverage.
`allow_source_coverage` is false. In real scenes, unmatched predictions usually
receive no background classification loss; exceptions are duplicates overlapping
annotated plates and predictions centered in known padding. This avoids treating
missing real plates as negatives, but leaves unrelated real background largely
unconstrained. See [classification masking](../../src/lpr/losses.py#L43).

Half the inputs are procedural composites that provide full background labels.
Their backgrounds are color/noise and random lines, not the real text and objects
encountered at deployment. See [composition](../../src/lpr/data.py#L23).
Manual external inspection found accepted detections on a bottle crate, taxi roof
sign, roadside sign, and vest text. At the final checkpoint, LSV has 2,711 accepted
outputs against 1,212 annotated plates, but only 10 duplicate predictions.
Source omissions explain some unmatched partial plates; sampled clear background
errors cannot be dismissed as annotation omissions.

This is a supervision-design compromise, not a sufficient long-term replacement
for clean complete scenes, verified negative regions, and realistic hard negatives.

## Evaluation and selection failures

1. Training selection relied on a repeatedly reused 105-image monitoring pool.
   Later inspection found transcription errors and a real identity shared with
   training under different source labels. Exact-string split checks did not
   catch the latter. Independent province/domain checks should have preceded
   claims about robustness.
2. `best.pt` is selected by the in-process single-scale greedy protocol, whereas
   deployment uses multiscale beam search. Those selection objectives differ.
3. The finishing workflow defaults to exporting `last.pt`, not a checkpoint
   selected under the deployment protocol. `best.pt` is step 15,000, while
   `inference.pt` contains step 20,000. See the [default](../../tools/finish_evaluation.py#L17).
4. On the unchanged monitoring pool and fixed deployment protocol, step 15,000 to
   20,000 retains 114 exact readable matches but grows accepted predictions from
   147 to 180; F1 falls from 83.52% to 74.51%. This is evidence of late false-positive
   drift on that pool, not proof that every external domain worsens: the final
   external benchmark and LSV scores modestly improve over step 15,000.
5. Directly running a full-scene detector on tightly cropped plate images caused
   the earlier 0% crop-pipeline result. That score is a real pipeline failure but
   cannot be described as zero intrinsic OCR ability. The later 33.65% provided-
   region diagnostic changes scale/context, localization, and query conditioning;
   it cannot isolate which change caused the recovery.

## Architecture questions that remain hypotheses

The text head is randomly initialized and trained jointly with new detection and
geometry heads. Regional OCR memory includes the detection instance embedding,
which can carry source/context priors. OCR uses detached predicted geometry, so
the recognition loss does not directly optimize the corner coordinates. The
corner head also restricts offsets to 25% of predicted box size. These are concrete
implementation facts, but their contributions to the observed errors have not
been isolated. They should not be presented as proven primary causes.

There is no current evidence that total 16-query collapse is the main failure:
all query indices receive matches in final project-test scoring, and duplicate
counts are small compared with unrelated accepted detections. Query usage is
uneven; that alone is not collapse. Matching and numerical loss checks inspected
in this audit did not reveal a single confirmed defect explaining all errors.

## Required next validation before further training

- Freeze the current weights, historical metrics, and supplied benchmark. Do not
  keep selecting settings on the 50-image benchmark and call it independent test.
- Establish reviewed validation with identity/sequence separation, province
  coverage, complete scene annotations, and explicit unreadable/ignore policy.
- Establish an isolated OCR reference at a fixed input scale, then compare region
  quality and query conditioning one factor at a time on validation.
- Validate province/identity-aware sampling and real background negatives before
  a short fine-tuning experiment. Keep a broad retention set to measure regression.
- Select and export checkpoints using the actual deployment protocol and one
  declared validation policy. Report threshold-dependent recall as well as F1.

No new training has been started. The strongest supported diagnosis is a
combination of skewed training exposure, insufficient real-background supervision,
and evaluation/selection practices that hid the gap. Controlled experiments are
still needed to assign a numerical share of blame to each component.
