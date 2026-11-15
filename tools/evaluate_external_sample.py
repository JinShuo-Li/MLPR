"""Freeze and score a random external-data sample without writing TensorBoard events."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from lpr.data import PlateDataset, collate
from lpr.evaluate import collect_predictions, metrics
from lpr.inference import fuse_predictions
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer
from tools.evaluate_external import crop_metrics


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='runs/augmentation_80k/last.pt')
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261115)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    root = Path('data/manifests/external_evaluation')
    pool, input_hashes = [], {}
    for source in ['crop_2025_all', 'lsv_author_samples_all']:
        path = root / (source + '.jsonl')
        input_hashes[str(path)] = sha(path)
        pool.extend((source, json.loads(line)) for line in path.read_text().splitlines() if line.strip())
    pool.sort(key=lambda item: item[1]['image_id'])
    sample = random.Random(args.seed).sample(pool, args.count)
    assert len({r['image_id'] for _, r in sample}) == args.count
    assert len({r['image_sha256'] for _, r in sample}) == args.count
    for _, record in sample:
        path = Path(record['image_path'])
        if sha(path) != record['image_sha256']:
            raise ValueError(f'Image changed: {record["image_id"]}')
        im = cv2.imread(str(path))
        if im is None or im.shape[:2] != (record['height'], record['width']):
            raise ValueError(f'Invalid image: {record["image_id"]}')
    # Read and hash one open inode, even if training atomically replaces last.pt.
    with Path(args.checkpoint).open('rb') as stream:
        checkpoint_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location='cpu', weights_only=False)
    step = state['step']
    output = args.output or Path('data/audits') / (
        f'external_sample_{args.count}_seed{args.seed}_step{step:06d}_' +
        datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True, exist_ok=False)
    chosen = [r for _, r in sample]
    (output / 'sample_all.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in chosen))
    protocol = json.loads(Path('configs/inference_reviewed.json').read_text())
    protocol.update(batch_size=1, region_batch_size=8, threshold=.8)
    train_hashes, train_labels = set(), set()
    with Path('data/manifests/project80/train.jsonl').open() as stream:
        for line in stream:
            record = json.loads(line)
            train_hashes.add(record['image_sha256'])
            train_labels.update(o.get('text', '') for o in record['objects'] if o.get('text'))
    isolation = {}
    for source in sorted({name for name, _ in sample}):
        rows = [r for name, r in sample if name == source]
        labels = {o['text'] for r in rows for o in r['objects'] if o.get('text_valid')}
        isolation[source] = {'images': len(rows),
            'exact_training_image_overlap': sum(r['image_sha256'] in train_hashes for r in rows),
            'images_with_known_training_label': sum(any(o.get('text') in train_labels for o in r['objects']) for r in rows),
            'unique_readable_identity_strings': len(labels),
            'identity_strings_seen_in_training': len(labels & train_labels)}
    configuration = {'checkpoint': args.checkpoint, 'checkpoint_step': step,
        'evaluation_domain': 'OOD',
        'dataset_designations': {'crop_2025_all': 'OOD-Crop', 'lsv_author_samples_all': 'OOD-Scene'},
        'checkpoint_sha256': checkpoint_hash, 'count': args.count, 'seed': args.seed,
        'sampling': 'Uniform without replacement over sorted combined manifest records; no outcome filtering',
        'pool_images': len(pool), 'source_counts': dict(Counter(name for name, _ in sample)),
        'source_manifest_sha256': input_hashes, 'sample_sha256': sha(output / 'sample_all.jsonl'),
        'all_selected_image_hashes_and_dimensions_verified': True, 'training_overlap': isolation,
        'protocol': protocol, 'weights_updated': False, 'threshold_tuned': False,
        'tensorboard_written': False, 'cuda_allocator_fraction': .10}
    (output / 'configuration.json').write_text(json.dumps(configuration, indent=2) + '\n')
    torch.save({k: state[k] for k in ['model','model_config','vocabulary','step','image_size','threshold']},
               output / 'model_snapshot.pt')
    tokenizer = Tokenizer(**state['vocabulary'])
    model = PlateModel(len(tokenizer), pretrained=False, **state['model_config']).cuda().eval()
    model.load_state_dict(state['model'])
    del state, train_hashes, train_labels
    print('FROZEN ' + json.dumps({'output': str(output), 'step': step,
                                  'sources': configuration['source_counts']}), flush=True)
    results = {}
    for source in ['lsv_author_samples_all', 'crop_2025_all']:
        rows = [r for name, r in sample if name == source]
        if not rows:
            continue
        manifest = output / (source + '.jsonl')
        manifest.write_text(''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in rows))
        start = time.perf_counter()
        scales = []
        for size in protocol['scales']:
            loader = DataLoader(PlateDataset(manifest, tuple(size), include_native=model.native_roi),
                                batch_size=1, num_workers=2, pin_memory=True, collate_fn=collate)
            class Progress:
                def __iter__(self):
                    for index, batch in enumerate(loader, 1):
                        yield batch
                        if index % 100 == 0 or index == len(rows):
                            print(json.dumps({'source':source,'scale':size,'done':index,'total':len(rows)}),flush=True)
            predictions = collect_predictions(model, Progress(), tokenizer, protocol=protocol)
            (output / f'{source}_{size[0]}.predictions.json').write_text(json.dumps(predictions, ensure_ascii=True))
            scales.append(predictions)
        predictions = fuse_predictions(scales[0], scales[1], protocol['text_score_weight'])
        (output / f'{source}.predictions.json').write_text(json.dumps(predictions, ensure_ascii=True))
        if source == 'crop_2025_all':
            result = crop_metrics(predictions, .8)
            result['scope'] = 'Provided-crop images through the unchanged predicted-region pipeline. Top-scoring accepted transcription only; no GT-region OCR or full-scene geometry claim.'
        else:
            result = metrics(predictions, .8)
            result['scope'] = 'Random subset of author-provided LSV sample; source annotations are not manually certified complete.'
            nonempty = [r for r in predictions if r['gt']]
            result['nonempty_scene_metrics'] = metrics(nonempty, .8) if nonempty else None
            result['by_sequence'] = {sequence: metrics([r for r in predictions if '/'.join(r['image_id'].split('/')[1:-1]) == sequence], .8)
                                     for sequence in sorted({r['sequence'] for r in rows})}
        result.update(evaluation_domain='OOD', dataset_designation=configuration['dataset_designations'][source],
                      checkpoint_step=step, elapsed_seconds_shared_with_training=time.perf_counter()-start,
                      images_filtered_after_sampling=0, tensorboard_written=False)
        (output / (source + '.metrics.json')).write_text(json.dumps(result, ensure_ascii=True, indent=2) + '\n')
        results[source] = result
        print('RESULT ' + source + ' ' + json.dumps(result, ensure_ascii=True), flush=True)
    (output / 'results.json').write_text(json.dumps({'configuration': configuration, 'results': results}, ensure_ascii=True, indent=2) + '\n')
    (output / 'COMPLETE.json').write_text(json.dumps({'checkpoint_step':step,'images':args.count,'status':'complete','tensorboard_written':False})+'\n')
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()
