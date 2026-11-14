"""Compare fixed-checkpoint inference protocols beside the active training job."""

import copy
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from lpr.data import PlateDataset, collate
from lpr.evaluate import collect_predictions, metrics
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer
from lpr.inference import fuse_predictions


def select_protocol(results, directory, thresholds):
    baseline_scene = results[0]['baseline_threshold_090']['full_scene_success_rate']
    eligible_protocols = []
    for result in results:
        sweep = json.loads((directory / f"{result['name']}.sweep.json").read_text())
        eligible = [v for v in sweep if v['detection_recall'] >= .97
                    and v['full_scene_success_rate'] >= baseline_scene]
        result['balanced'] = max(eligible, key=lambda v: (v['e2e_f1'], v['full_scene_success_rate'])) if eligible else None
        if eligible:
            eligible_protocols.append(result)
    winner = max(eligible_protocols, key=lambda r: (r['balanced']['e2e_f1'], r['balanced']['full_scene_success_rate']))
    selected = dict(winner['protocol'], text_score_weight=winner['balanced']['text_score_weight'],
                    threshold=winner['balanced']['confidence_threshold'], calibration_step=winner['step'],
                    threshold_candidates=thresholds, minimum_detection_recall=.97,
                    manifest_sha256=hashlib.sha256(Path('data/manifests/project80/val_reviewed.jsonl').read_bytes()).hexdigest(),
                    protocol_id=winner['name'])
    (directory / 'comparison.json').write_text(json.dumps(results, indent=2) + '\n')
    (directory / 'selected_protocol.json').write_text(json.dumps(selected, indent=2) + '\n')
    print('SELECTED ' + json.dumps(selected), flush=True)
    return selected


def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.12)
    directory = Path('runs/inference_ablation')
    checkpoint_path = sorted(directory.glob('checkpoint_*.pt'))[-1]
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    step = state['step']
    model = PlateModel(len(state['vocabulary']['characters']) + 4, pretrained=False, **state['model_config']).cuda()
    model.load_state_dict(state['model']); model.eval()
    tokenizer = Tokenizer(**state['vocabulary'])
    del state
    manifest = Path('data/manifests/project80/val_reviewed.jsonl')
    protocols = [
        ('greedy_512', {'image_size': [512, 896], 'beam_width': 1, 'crop_margins': [0.]}),
        ('beam3_512', {'image_size': [512, 896], 'beam_width': 3, 'crop_margins': [0.]}),
        ('beam3_margin_512', {'image_size': [512, 896], 'beam_width': 3, 'crop_margins': [.08]}),
        ('beam3_crops_512', {'image_size': [512, 896], 'beam_width': 3, 'crop_margins': [0., .08]}),
        ('beam3_768', {'image_size': [768, 1344], 'beam_width': 3, 'crop_margins': [0.]}),
    ]
    thresholds = [.1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .93, .95, .97, .98, .99, .995, .999]
    results = []
    for name, protocol in protocols:
        protocol.update(batch_size=1, region_batch_size=8, text_score_weight=0.)
        dataset = PlateDataset(manifest, tuple(protocol['image_size']))
        loader = DataLoader(dataset, batch_size=1, num_workers=2, pin_memory=True, collate_fn=collate)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        records = collect_predictions(model, loader, tokenizer, protocol=protocol)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        (directory / f'{name}.predictions.json').write_text(json.dumps(records, ensure_ascii=True))
        baseline = metrics(records, .9)
        sweep = []
        for weight in [0., .5, 1.]:
            rescored = copy.deepcopy(records)
            for record in rescored:
                for pred in record['pred']:
                    pred['score'] = pred['detection_score'] * pred['text_confidence'] ** weight
            for threshold in thresholds:
                values = metrics(rescored, threshold, include_ap=False)
                sweep.append({'text_score_weight': weight, **values})
        best = max(sweep, key=lambda v: (v['e2e_f1'], v['full_scene_success_rate'], v['detection_f1']))
        result = {'name': name, 'step': step, 'protocol': protocol,
                  'baseline_threshold_090': baseline, 'calibrated': best,
                  'elapsed_seconds_with_concurrent_training': elapsed,
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
        results.append(result)
        (directory / f'{name}.sweep.json').write_text(json.dumps(sweep, indent=2))
        print(json.dumps(result), flush=True)
        (directory / 'comparison.json').write_text(json.dumps(results, indent=2) + '\n')
        del records, loader
        torch.cuda.empty_cache()
    first = json.loads((directory / 'beam3_512.predictions.json').read_text())
    second = json.loads((directory / 'beam3_768.predictions.json').read_text())
    records = fuse_predictions(first, second, 0.)
    sweep = []
    for weight in [0., .5, 1.]:
        for record in records:
            for pred in record['pred']:
                pred['score'] = pred['detection_score'] * pred['text_confidence'] ** weight
        for threshold in thresholds:
            sweep.append({'text_score_weight': weight, **metrics(records, threshold, include_ap=False)})
    name = 'ensemble_beam3_512_768'
    (directory / f'{name}.sweep.json').write_text(json.dumps(sweep, indent=2))
    results.append({'name': name, 'step': step, 'protocol': {
        'image_size': [512, 896], 'scales': [[512, 896], [768, 1344]], 'beam_width': 3,
        'crop_margins': [0.], 'batch_size': 1, 'region_batch_size': 8, 'text_score_weight': 0.},
        'baseline_threshold_090': metrics(fuse_predictions(first, second, 0.), .9),
        'calibrated': max(sweep, key=lambda v: v['e2e_f1']),
        'elapsed_seconds_with_concurrent_training': None, 'peak_allocated_gib': None, 'peak_reserved_gib': None})
    select_protocol(results, directory, thresholds)


if __name__ == '__main__':
    main()
