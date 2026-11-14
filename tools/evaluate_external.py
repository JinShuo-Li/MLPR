"""Evaluate frozen weights on complete acquired external data, without fine-tuning."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from lpr.data import PlateDataset, collate
from lpr.evaluate import collect_predictions, edit_distance, metrics
from lpr.inference import fuse_predictions
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer


class ProgressLoader:
    def __init__(self, loader, task, scale):
        self.loader, self.task, self.scale = loader, task, scale

    def __iter__(self):
        count, last = 0, 0
        for batch in self.loader:
            yield batch
            count += len(batch[2])
            if count - last >= 500 or count == len(self.loader.dataset):
                print(json.dumps({'task': self.task, 'scale': self.scale,
                                  'processed': count, 'total': len(self.loader.dataset)}), flush=True)
                last = count


def crop_metrics(records, threshold):
    identities, provinces = defaultdict(list), defaultdict(list)
    correct = strict = any_exact = chars = errors = no_output = multiple = 0
    for record in records:
        gt = record['gt'][0]['text']
        predictions = sorted([p for p in record['pred'] if p['score'] >= threshold], key=lambda p: p['score'], reverse=True)
        text = predictions[0]['text'] if predictions else ''
        success = text == gt
        correct += success
        strict += success and len(predictions) == 1
        any_exact += any(p['text'] == gt for p in predictions)
        no_output += not predictions
        multiple += len(predictions) > 1
        chars += len(gt); errors += edit_distance(text, gt)
        identities[gt].append(success); provinces[gt[0]].append(success)
    return {'images': len(records), 'top1_exact_accuracy': correct / len(records),
            'strict_single_output_accuracy': strict / len(records),
            'any_accepted_prediction_exact_accuracy': any_exact / len(records),
            'top1_character_error_rate': errors / chars,
            'correct_top1_images': correct, 'no_accepted_output_images': no_output,
            'multiple_accepted_output_images': multiple,
            'unique_label_strings': len(identities),
            'label_identity_macro_top1_accuracy': float(np.mean([np.mean(v) for v in identities.values()])),
            'province_macro_top1_accuracy': float(np.mean([np.mean(v) for v in provinces.values()])),
            'by_province': {key: {'images': len(v), 'top1_exact_accuracy': float(np.mean(v))} for key, v in sorted(provinces.items())}}


def run_signature(checkpoint, protocol, manifests):
    semantic_protocol = {k: v for k, v in protocol.items()
                         if k not in {'batch_size', 'region_batch_size'}}
    with open(checkpoint, 'rb') as stream:
        checkpoint_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'checkpoint_sha256': checkpoint_digest,
            'protocol': semantic_protocol,
            'manifests': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in manifests}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoints/base_step_015000.pt')
    parser.add_argument('--output', type=Path, default=Path('runs/external_eval_step15000'))
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--region-batch-size', type=int, default=32)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    tokenizer = Tokenizer(**state['vocabulary'])
    model = PlateModel(len(tokenizer), pretrained=False, **state['model_config']).cuda().eval()
    model.load_state_dict(state['model']); step = state['step']; del state
    protocol = json.loads(Path('configs/inference_reviewed.json').read_text())
    protocol['region_batch_size'] = args.region_batch_size
    tasks = [('crop_2025_all', 'crop_2025_all.jsonl'), ('lsv_author_samples_all', 'lsv_author_samples_all.jsonl')]
    signature = run_signature(args.checkpoint, protocol,
                              [Path('data/manifests/external_evaluation') / name for _, name in tasks])
    configuration_path = args.output / 'configuration.json'
    if any(args.output.glob('*.predictions.json')):
        previous = json.loads(configuration_path.read_text())
        if previous.get('run_signature') != signature:
            raise ValueError('Cached predictions have a different or unverified run signature; use a fresh output directory.')
    config = {'checkpoint': args.checkpoint, 'step': step, 'protocol': protocol,
              'batch_size': args.batch_size, 'cuda_allocator_fraction': .10,
              'weights_updated': False, 'threshold_tuned_on_external_data': False,
              'run_signature': signature}
    configuration_path.write_text(json.dumps(config, indent=2) + '\n')
    for task, filename in tasks:
        manifest = Path('data/manifests/external_evaluation') / filename
        if (args.output / f'{task}.json').exists():
            print('Already evaluated ' + task, flush=True)
            continue
        start = time.perf_counter(); scales = []; reused_scales = []
        torch.cuda.reset_peak_memory_stats()
        for size in protocol['scales']:
            cache = args.output / f'{task}_{size[0]}.predictions.json'
            if cache.exists():
                predictions = json.loads(cache.read_text())
                expected_ids = [json.loads(line)['image_id'] for line in manifest.read_text().splitlines()]
                if [r['image_id'] for r in predictions] != expected_ids:
                    raise ValueError(f'Incomplete or mismatched scale cache: {cache}')
                scales.append(predictions)
                reused_scales.append(size)
                print(f'Reused complete scale cache: {cache}', flush=True)
                continue
            loader = DataLoader(PlateDataset(manifest, tuple(size)), batch_size=args.batch_size,
                                num_workers=2, pin_memory=True, collate_fn=collate)
            predictions = collect_predictions(model, ProgressLoader(loader, task, size), tokenizer, protocol=protocol)
            scales.append(predictions)
            temporary = cache.with_suffix('.tmp')
            temporary.write_text(json.dumps(predictions, ensure_ascii=True))
            temporary.replace(cache)
            del loader
        records = fuse_predictions(scales[0], scales[1], protocol['text_score_weight'])
        (args.output / f'{task}.predictions.json').write_text(json.dumps(records, ensure_ascii=True))
        if task == 'crop_2025_all':
            result = crop_metrics(records, protocol['threshold'])
            result['by_upstream_split'] = {split: crop_metrics([r for r in records if r['image_id'].split('/')[1] == split], protocol['threshold']) for split in ['train', 'val']}
            result['evaluation_scope'] = 'Complete provided-crop dataset. Text/count metrics only; no valid full-scene detection or E2E geometry claim.'
            result['selection'] = 'Top accepted prediction ranked by model score; GT is used only for scoring, not candidate selection.'
            result['upstream_train_val_identity_overlap'] = len(
                {r['gt'][0]['text'] for r in records if '/train/' in r['image_id']} &
                {r['gt'][0]['text'] for r in records if '/val/' in r['image_id']})
        else:
            result = metrics(records, protocol['threshold'])
            result['by_sequence'] = {sequence: metrics([r for r in records if '/'.join(r['image_id'].split('/')[1:-1]) == sequence], protocol['threshold'])
                                     for sequence in sorted({'/'.join(r['image_id'].split('/')[1:-1]) for r in records})}
            result['evaluation_scope'] = 'All 900 frames of the author-provided sample from three sequences, not the complete LSV-LP release. Source annotation completeness is not certified.'
        result.update(step=step, protocol_id=protocol['protocol_id'], threshold=protocol['threshold'],
                      manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                      elapsed_seconds_with_concurrent_training=time.perf_counter() - start,
                      reused_scales_excluded_from_elapsed=reused_scales,
                      gpu_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                      inference_batch_size=args.batch_size)
        (args.output / f'{task}.json').write_text(json.dumps(result, ensure_ascii=True, indent=2) + '\n')
        print('RESULT ' + json.dumps(result, ensure_ascii=True), flush=True)
        del records, predictions, scales
        torch.cuda.empty_cache()
    (args.output / 'COMPLETE.json').write_text(json.dumps({'status': 'complete', 'checkpoint_step': step}) + '\n')


if __name__ == '__main__':
    main()
