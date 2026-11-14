"""Publish aggregate external evaluation results without identifying predictions."""

import argparse
import copy
import json
from pathlib import Path

from lpr.evaluate import metrics


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path('runs/external_eval_step15000'))
    parser.add_argument('--output', type=Path, default=Path('reports/external_evaluation_step15000'))
    args = parser.parse_args()
    complete = json.loads((args.run / 'COMPLETE.json').read_text())
    if complete['status'] != 'complete':
        raise ValueError('Both complete input collections must finish before publishing.')
    config = json.loads((args.run / 'configuration.json').read_text())
    crop = json.loads((args.run / 'crop_2025_all.json').read_text())
    scene = json.loads((args.run / 'lsv_author_samples_all.json').read_text())
    assert crop['images'] == 12590 and scene['images'] == 900
    assert crop['step'] == scene['step'] == config['step'] == complete['checkpoint_step']
    records = json.loads((args.run / 'lsv_author_samples_all.predictions.json').read_text())
    normalized = copy.deepcopy(records)
    changed = 0
    for record in normalized:
        for target in record['gt']:
            if target['readable'] and 'I' in target['text']:
                target['text'] = target['text'].replace('I', '1')
                changed += 1
    sensitivity = {
        'policy': 'Diagnostic only: replace I with 1 in every readable source target; predictions and primary labels remain unchanged. This is not a certified relabeling.',
        'changed_targets': changed,
        'metrics': metrics(normalized, config['protocol']['threshold']),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in [('configuration', config), ('crop_2025_all', crop),
                        ('lsv_author_samples_all', scene), ('annotation_sensitivity', sensitivity)]:
        write_json(args.output / f'{name}.json', value)
    preparation = json.loads(Path('data/manifests/external_evaluation/preparation.json').read_text())
    write_json(args.output / 'preparation.json', preparation)
    percent = lambda value: f'{value:.2%}'
    crop_rows = [f'| All acquired crops | {crop["images"]:,} | {percent(crop["top1_exact_accuracy"])} | {percent(crop["strict_single_output_accuracy"])} |']
    for split, value in crop['by_upstream_split'].items():
        crop_rows.append(f'| Upstream {split} | {value["images"]:,} | {percent(value["top1_exact_accuracy"])} | {percent(value["strict_single_output_accuracy"])} |')
    scene_rows = []
    for name, value in [('All sample frames', scene), *scene['by_sequence'].items()]:
        scene_rows.append(f'| {name} | {value["images"]:,} | {percent(value["detection_recall"])} | {percent(value["e2e_f1"])} | {percent(value["full_scene_success_rate"])} |')
    text = f'''# Frozen step-{config['step']:,} external evaluation

No fine-tuning or external threshold selection preceded these results. Inference
uses the saved two-scale beam-3 protocol at threshold 0.5, with predicted regions.
See [dataset scope, annotation audit, and reproduction](../../docs/external_evaluation.md).

## Complete acquired crop set

| Partition | Images | Top-1 exact text | Exact text with exactly one output |
| --- | ---: | ---: | ---: |
{chr(10).join(crop_rows)}

Image accuracy includes missing outputs as failures. Identity-macro accuracy is
**{percent(crop['label_identity_macro_top1_accuracy'])}**, province-macro accuracy
**{percent(crop['province_macro_top1_accuracy'])}**, and character error rate
**{percent(crop['top1_character_error_rate'])}**. There are
{crop['no_accepted_output_images']:,} images with no accepted prediction and
{crop['multiple_accepted_output_images']:,} with multiple accepted predictions.

These are provided-crop recognition results, not full-scene detection or E2E
metrics. All 12,590 acquired images are included. The upstream partitions share
{crop['upstream_train_val_identity_overlap']:,} label strings and the source is
94.2% Zhejiang images; repeated labels and frames reduce effective diversity.
Neither partition was used to train these weights.

## Complete LSV-LP author sample

| Sequence | Frames | Detection recall | E2E F1 | Entire scene correct |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(scene_rows)}

This is all **900 frames of the downloaded author sample**, not the complete
LSV-LP dataset. There are {scene['gt_plates']:,} annotated plates and
{scene['readable_gt_plates']:,} readable targets. The 25 source-unreadable targets
remain in detection evaluation. All 198 readable targets containing unsupported
`I` remain in the primary exact-text denominator. Partial-plate omissions were
observed during manual inspection, so annotation completeness is not certified.

A separate `I` to `1` target sensitivity analysis changes {changed} targets and
produces E2E F1 **{percent(sensitivity['metrics']['e2e_f1'])}** and full-scene success
**{percent(sensitivity['metrics']['full_scene_success_rate'])}**. It is a label-format
diagnostic, not a replacement primary score or a fully reviewed correction set.

## Artifacts and limits

JSON files contain complete aggregate metrics, partition/sequence breakdowns,
manifest and checkpoint fingerprints, and resource settings. Images and
per-image predictions remain local. Image batching was reduced after an
allocator-cap failure; the completed first scale was reused. Recorded crop
elapsed time therefore excludes that reused scale and is not an inference
benchmark. Training ran concurrently.

The existing reviewed 105-image pool served protocol selection and monitoring;
later inspection found transcription errors and a mislabeled identity shared
with training. Its historical scores are not a clean independent benchmark and
should not be compared directly with these new source distributions.
'''
    (args.output / 'README.md').write_text(text)
    print(args.output / 'README.md')


if __name__ == '__main__':
    main()
