"""Evaluate fixed-checkpoint inference components on the frozen ID-1000 set."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from lpr.data import PlateDataset, collate
from lpr.evaluate import collect_predictions, metrics
from lpr.inference import fuse_predictions
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer
from tools.benchmark_protocol import load_frozen_benchmark, sha256


def score(predictions, rows, threshold):
    if [r['image_id'] for r in predictions] != [r['image_id'] for r in rows]:
        raise ValueError('Predictions do not match frozen benchmark membership and order.')
    values = metrics(predictions, threshold)
    sources = {r['image_id']: r['source'] for r in rows}
    values['by_source'] = {s: metrics([p for p in predictions if sources[p['image_id']] == s], threshold)
                           for s in sorted(set(sources.values()))}
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    frozen, rows = load_frozen_benchmark()
    reference = json.loads((args.reference_run / 'results.json').read_text())
    if reference['configuration']['sample_sha256'] != frozen['manifest_sha256']:
        raise ValueError('Reference run uses different membership.')
    protocol = reference['configuration']['protocol']
    if protocol['threshold'] != .8 or protocol['beam_width'] != 3:
        raise ValueError('Unexpected reference protocol.')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if state['step'] != reference['configuration']['checkpoint_step']:
        raise ValueError('Checkpoint step differs from the reference.')
    output = args.output or Path('data/audits') / ('paper_ablations_step%06d_' % state['step'] +
             datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True, exist_ok=False)
    plan = {'checkpoint': args.checkpoint, 'checkpoint_sha256': sha256(args.checkpoint),
            'checkpoint_step': state['step'], 'benchmark': frozen, 'reference_run': str(args.reference_run),
            'reference_results_sha256': sha256(args.reference_run / 'results.json'),
            'protocol': protocol, 'variants': {
                'full': 'Recorded two-scale beam-3 reference.',
                'single_scale_512': 'Reuse the recorded 512x896 beam-3 predictions without cross-scale fusion.',
                'greedy': 'Beam width 1 at both scales; all other settings unchanged.',
                'no_province_bias': 'Disable the visual province logit bias; retain native features and classifier.',
                'no_native_fusion': 'Zero the native feature-fusion gate; retain native visual province predictions and validity masks.'},
            'weights_trained': False, 'threshold_tuned': False, 'tensorboard_written': False}
    (output / 'configuration.json').write_text(json.dumps(plan, indent=2)+'\n')
    results = {'full': reference['metrics']}
    cached = json.loads((args.reference_run / 'predictions_512.json').read_text())
    results['single_scale_512'] = score(cached, rows, .8)
    (output / 'single_scale_512.predictions.json').write_text(json.dumps(cached, ensure_ascii=True))
    tokenizer = Tokenizer(**state['vocabulary'])
    model = PlateModel(len(tokenizer), pretrained=False, **state['model_config']).cuda().eval()
    original_bias = model.province_bias
    for variant in ['greedy', 'no_province_bias', 'no_native_fusion']:
        model.load_state_dict(state['model'])
        model.province_bias = original_bias
        current = dict(protocol)
        if variant == 'greedy':
            current['beam_width'] = 1
        elif variant == 'no_province_bias':
            model.province_bias = lambda logits: None
        else:
            with torch.no_grad():
                model.native_gate.fill_(-1000)
        print('START '+variant, flush=True)
        start = time.perf_counter()
        scales = []
        for size in current['scales']:
            loader = DataLoader(PlateDataset(frozen['local_manifest'], tuple(size), include_native=True),
                                batch_size=1, num_workers=2, pin_memory=True, collate_fn=collate)
            class Progress:
                def __iter__(self):
                    for index, batch in enumerate(loader, 1):
                        yield batch
                        if index % 200 == 0:
                            print(json.dumps({'variant': variant, 'scale': size, 'done': index, 'total': len(rows)}), flush=True)
            predictions = collect_predictions(model, Progress(), tokenizer, protocol=current)
            (output / f'{variant}_{size[0]}.predictions.json').write_text(json.dumps(predictions, ensure_ascii=True))
            scales.append(predictions)
        predictions = fuse_predictions(scales[0], scales[1], current['text_score_weight'])
        (output / f'{variant}.predictions.json').write_text(json.dumps(predictions, ensure_ascii=True))
        values = score(predictions, rows, .8)
        values['elapsed_seconds_shared_with_training'] = time.perf_counter()-start
        results[variant] = values
        (output / 'results.json').write_text(json.dumps({'configuration': plan, 'results': results}, ensure_ascii=True, indent=2)+'\n')
        print('RESULT '+variant+' '+json.dumps({k:values[k] for k in ['e2e_f1','localized_ocr_exact_accuracy','full_scene_success_rate']}), flush=True)
    (output / 'COMPLETE.json').write_text(json.dumps({'status':'complete','images':len(rows),'variants':list(results),'tensorboard_written':False})+'\n')
    print('COMPLETE '+str(output), flush=True)


if __name__ == '__main__':
    main()
