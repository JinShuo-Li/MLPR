# Dataset Evidence and Completeness

Reviewed on 2026-11-14. This is a documentation review, not a download or visual audit. “Fully annotated” in a dataset description is not sufficient evidence that every background plate in every full image is annotated.

## Recommended acquisition order

1. CRPD, prioritizing its double- and multi-plate subsets.
2. CCPD and CCPD-Green for recognition and supported single-target pretraining.
3. A manually audited target-domain multi-plate validation set, including true negative scenes.
4. Optional external-domain datasets for explicit transfer experiments.

No downloaded dataset release is certified exhaustive by this proposal.

## Candidate evidence

| Dataset | Evidence from primary sources | Proposed role | Completeness limitation |
| --- | --- | --- | --- |
| CRPD | Official repository provides one annotation line per plate with quadrilateral, type, and content; the paper defines single, double, and multi subsets | Main Chinese multi-plate candidate | Actual files still require coverage, unreadable-marker, split, and licensing checks |
| CCPD / CCPD-Green | Official repository describes single-plate evaluation and seven/eight-character variants | OCR and supported single-plate pretraining | Not evidence of multi-plate exhaustive supervision |
| CLPD | Official repository provides image paths, four corners, and labels in a CSV; the CRPD paper categorizes it as single-plate | Small supplementary robustness set | Not a substitute for crowded-scene data |
| UFPR-ALPR | Author page describes 4,500 images, 150 vehicles, vehicle/plate/character annotations | Brazilian-domain transfer/control | Rich target annotations do not establish exhaustive labeling of all background plates |
| AOLP | Authors provide 2,049 images across access control, law enforcement, and road patrol | Optional Taiwanese-domain transfer/control | Reviewed author documentation does not establish exhaustive multi-plate coverage |

Sources: [CRPD repository](https://github.com/yxgong0/CRPD), [CRPD paper](https://arxiv.org/abs/2205.03582), [CCPD repository](https://github.com/detectRecog/CCPD), [CLPD repository](https://github.com/wangpengnorman/CLPD_dataset), [UFPR author page](https://web.inf.ufpr.br/vri/databases/ufpr-alpr/), and [AOLP author repository](https://github.com/AvLab-CV/AOLP).

## Why CRPD is the strongest initial candidate

The [CRPD paper, Section 3](https://arxiv.org/html/2205.03582v1) explicitly defines single as one plate, double as two, and multi as three or more. It also says that plates too small or blurred to read remain annotated, with special characters replacing unreadable content. This is useful evidence for separating detection targets from OCR validity.

Its approximate split description gives 25k training, 6.25k validation, and 2.3k test images overall. The multi subset contributes about 1k training, 0.25k validation, and 0.3k test images. Use actual manifest counts from the downloaded release rather than these rounded publication figures.

The [official annotation format](https://github.com/yxgong0/CRPD) is:

```text
x1, y1, x2, y2, x3, y3, x4, y4, type, content
```

Each line denotes one plate. The initial four types are blue, yellow single-line, yellow double-line, and white. Native Chinese characters and unreadable markers need release-specific parsing.

This supports selecting CRPD first. It does not prove that there are no omitted tiny, occluded, truncated, or background plates in the actual release.

## Why CCPD cannot validate query capacity

The [official CCPD evaluation description](https://github.com/detectRecog/CCPD) assumes a single plate and permits one predicted box per image. CCPD-Green adds eight-character new-energy plates. These properties make it useful for OCR diversity, but a single-target benchmark cannot establish that 16 slots separate multiple real instances.

Do not report the official top-one CCPD metric as the multi-instance set metric. Keep both if benchmarking against published results.

## Annotation completeness audit

Define the operational scope first: minimum visible size, partial-visibility policy, whether plate-like signs count, and how unreadable text is represented.

For each source:

1. Audit a random sample stratified by plate count, size, camera, day/night, and difficulty. An initial 300 to 500 images is a practical screen, not a statistical guarantee.
2. Overlay every annotation and independently enumerate visible in-scope plates.
3. Record missing objects, invalid geometry, inconsistent corner order, duplicate labels, unreadable text conventions, and unsupported formats.
4. Use a pretrained detector only to propose suspicious regions for manual review; predictions are not ground truth.
5. Route each image to complete-scene, OCR-crop-only, relabel, or exclude.
6. Track audit sample size, sampling method, disagreements, and missing-object rates by stratum.
7. Fully review the project evaluation set and resolve disagreements with a second pass.

A sample with no observed omissions is evidence about that sample, not a certificate for all images. For final full-scene training, use per-image reviewed coverage or a documented source audit policy with explicit residual uncertainty.

## Licensing and availability

Check each release's own terms before acquisition or use. Do not infer commercial permission from a public GitHub repository or downloadable archive. The UFPR author page explicitly restricts its dataset to academic/non-commercial research. CRPD access links and terms must be verified at acquisition; a dataset access link is not a redistribution license.

Do not commit raw images, transcripts, downloaded archives, or access credentials. This repository contains only the plan and eventual source code unless a separately approved distribution policy is established.
