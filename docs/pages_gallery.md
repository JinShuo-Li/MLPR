# Results gallery

The [GitHub Pages gallery](https://jinshuo-li.github.io/vit-detr-alpr/) is a buildless English static page published from `site/`. The repository stays private; the selected gallery is public. Deployment uploads only `site/`, not the training data, checkpoints, reports, or other documentation.

The user authorized publishing these 15 identifying examples. This is a narrow exception to the repository's default restriction on committing identifying data. Source images are resized to WebP, and crops are generated from predicted quadrilaterals. No labels, weights, inference settings, or frozen validation artifacts are changed.

The data is the strict 173-scene independent core, evaluated with step-20,000 weights, the fixed two-scale beam-3 protocol, and threshold 0.8. A successful scene requires all GT plates to match predictions one-to-one at IoU >= 0.5 with exact strings and no extra detections. A challenging success has multiple plates or at least one plate whose annotated height is at most 8% of the source image height. There are 12 such successes and 75 failed scenes. With case IDs sorted, Python `random.Random(20261114)` samples 10 successes, then 5 failures, without replacement or resampling. The resulting sample happens to contain single-plate scenes; no multi-plate quota was imposed.

The page displays predicted boxes, optional dashed GT boxes, predicted-region crops, prediction/GT strings, joint scores, missed GT, and extra outputs. Exact, wrong-text, and extra predictions use distinct colors and text labels. Matching is identical to the evaluator's geometry-first Hungarian assignment. Published `site/selection.json` records sample membership, ground truth and predictions, model/freeze hashes, selection method, and complete core metrics. The outcome-conditioned gallery is not an accuracy estimate.

Rebuild in the configured local workspace:

```bash
conda activate lpr
python -m tools.build_pages_gallery
```

This requires the frozen dataset, completed baseline predictions, and their integrity receipts; these private artifacts are not in a clone. The script also writes a local contact sheet to `data/audits/independent_validation_v1/pages_preview.jpg`. Commit the renderer and generated `site/` changes; the Pages workflow deploys only that directory. Native browser automation is unavailable in the training environment; the generated image previews, HTML membership, local asset references, published HTTP responses, and deployment status were checked.
