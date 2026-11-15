"""Publish aggregate crop evaluation results without identifying predictions or events."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path('runs/external_eval_step15000'))
    parser.add_argument('--output', type=Path, default=Path('reports/external_evaluation_step15000'))
    args = parser.parse_args()
    complete = json.loads((args.run / 'COMPLETE.json').read_text())
    config = json.loads((args.run / 'configuration.json').read_text())
    crop = json.loads((args.run / 'crop_2025_all.json').read_text())
    if complete['status'] != 'complete' or crop['images'] != 12590:
        raise ValueError('The complete crop evaluation must finish before publishing.')
    if not crop['step'] == config['step'] == complete['checkpoint_step']:
        raise ValueError('Checkpoint steps differ across the evaluation artifacts.')
    # Export only the crop fingerprint, even when reading an older multi-input run.
    signature = config.get('run_signature', {})
    if 'manifests' in signature:
        signature['manifests'] = {k: v for k, v in signature['manifests'].items()
                                  if Path(k).name == 'crop_2025_all.jsonl'}
    args.output.mkdir(parents=True, exist_ok=True)
    preparation = json.loads(Path('data/manifests/external_evaluation/preparation.json').read_text())
    preparation = {k: v for k, v in preparation.items() if k.startswith('crop_') or k == 'filtering'}
    artifacts = {'configuration': config, 'crop_2025_all': crop, 'preparation': preparation}
    diagnostic_path = args.run / 'crop_provided_region_diagnostic.json'
    if diagnostic_path.exists():
        artifacts['crop_provided_region_diagnostic'] = json.loads(diagnostic_path.read_text())
    for name, value in artifacts.items():
        (args.output / f'{name}.json').write_text(json.dumps(value, ensure_ascii=True, indent=2) + '\n')
    rows = [('All acquired crops', crop), *crop.get('by_upstream_split', {}).items()]
    table = '\n'.join(f'| {name} | {r["images"]:,} | {r["top1_exact_accuracy"]:.2%} | '
                      f'{r["strict_single_output_accuracy"]:.2%} |' for name, r in rows)
    text = f'''# Frozen step-{config['step']:,} crop evaluation

Frozen weights and a fixed inference protocol; no external threshold tuning.
Provided crops are scored using the top accepted prediction, with missing outputs
counted as failures. No ground-truth region selects the predicted transcription.

| Partition | Images | Top-1 exact text | Exact text with exactly one output |
| --- | ---: | ---: | ---: |
{table}

Character error rate: {crop['top1_character_error_rate']:.2%}.
Identity-macro accuracy: {crop['label_identity_macro_top1_accuracy']:.2%}.
Province-macro accuracy: {crop['province_macro_top1_accuracy']:.2%}.

These are crop recognition results, not full-scene detection or E2E metrics.
See [scope and data limitations](../../docs/external_evaluation.md).
No TensorBoard events are written by this publisher.
'''
    if 'crop_provided_region_diagnostic' in artifacts:
        d = artifacts['crop_provided_region_diagnostic']
        text += f'''
## Exploratory provided-region diagnostic

Top-1 exact accuracy: {d['top1_exact_accuracy']:.2%}; CER: {d['top1_character_error_rate']:.2%}.
This post-hoc diagnostic fits each crop within 192 x 96 on a mean-color
512 x 896 canvas, supplies its region, uses zero instance conditioning and beam 3,
and applies no confidence rejection. It changes multiple pipeline components,
does not update weights, and must not replace the predicted-region result.
'''
    (args.output / 'README.md').write_text(text)
    print(args.output / 'README.md')


if __name__ == '__main__':
    main()
