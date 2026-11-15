"""Score a frozen random same-source test subset without TensorBoard events."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import torch
from torch.utils.data import DataLoader

from lpr.data import PlateDataset, collate
from lpr.evaluate import collect_predictions, metrics
from lpr.inference import fuse_predictions
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', type=Path, default=Path('data/manifests/project80/test_pool.jsonl'))
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261115)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    pool = sorted((json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()),
                  key=lambda r: r['image_id'])
    chosen = random.Random(args.seed).sample(pool, args.count)
    if len({r['image_id'] for r in chosen}) != args.count or len({r['image_sha256'] for r in chosen}) != args.count:
        raise ValueError('Sample contains duplicate image identifiers or byte hashes.')
    train_hashes, train_labels = set(), set()
    train_manifest = Path('data/manifests/project80/train.jsonl')
    with train_manifest.open() as stream:
        for line in stream:
            row = json.loads(line)
            train_hashes.add(row['image_sha256'])
            train_labels.update(o['text'] for o in row['objects'] if o.get('text'))
    labels = {o['text'] for r in chosen for o in r['objects'] if o.get('text_valid')}
    overlap = {'exact_training_image_hashes': sum(r['image_sha256'] in train_hashes for r in chosen),
               'readable_training_label_strings': len(labels & train_labels)}
    if any(overlap.values()):
        raise ValueError(f'Training overlap detected; do not silently filter the sample: {overlap}')
    for row in chosen:
        image = cv2.imread(row['image_path'])
        if sha(row['image_path']) != row['image_sha256'] or image is None or image.shape[:2] != (row['height'], row['width']):
            raise ValueError(f'Image hash or dimensions changed: {row["image_id"]}')
    with Path(args.checkpoint).open('rb') as stream:
        checkpoint_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location='cpu', weights_only=False)
    step = state['step']
    output = args.output or Path('data/audits') / (
        f'id_sample_{args.count}_seed{args.seed}_step{step:06d}_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / 'sample.jsonl'
    manifest.write_text(''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in chosen))
    protocol = json.loads(Path('configs/inference_reviewed.json').read_text())
    protocol.update(batch_size=1, region_batch_size=8, threshold=.8)
    sources = dict(Counter(r['source'] for r in chosen))
    config = {'checkpoint': args.checkpoint, 'checkpoint_sha256': checkpoint_hash, 'checkpoint_step': step,
              'evaluation_domain': 'ID', 'scope': 'Same-source project test pool; source annotations are partial or target-only, not certified exhaustive.',
              'count': args.count, 'seed': args.seed, 'pool_images': len(pool),
              'sampling': 'Uniform without replacement from image-ID-sorted full test pool; no outcome filtering.',
              'source_counts': sources, 'source_manifest': str(args.manifest), 'source_manifest_sha256': sha(args.manifest),
              'training_manifest_sha256': sha(train_manifest), 'sample_sha256': sha(manifest),
              'training_overlap': overlap, 'unique_readable_label_strings': len(labels),
              'all_selected_image_hashes_and_dimensions_verified': True,
              'plate_count_distribution': dict(Counter(len(r['objects']) for r in chosen)),
              'coverage_counts': dict(Counter(r.get('coverage', 'unknown') for r in chosen)),
              'protocol': protocol, 'weights_updated': False, 'threshold_tuned': False,
              'tensorboard_written': False, 'cuda_allocator_fraction': .10}
    (output / 'configuration.json').write_text(json.dumps(config, indent=2) + '\n')
    torch.save({k: state[k] for k in ['model', 'model_config', 'vocabulary', 'step', 'image_size', 'threshold']}, output / 'model_snapshot.pt')
    tokenizer = Tokenizer(**state['vocabulary'])
    model = PlateModel(len(tokenizer), pretrained=False, **state['model_config']).cuda().eval()
    model.load_state_dict(state['model'])
    del state, pool, train_hashes, train_labels
    print('FROZEN ' + json.dumps({'output': str(output), 'step': step, 'sources': sources, 'overlap': overlap}), flush=True)
    start = time.perf_counter()
    scales = []
    for size in protocol['scales']:
        loader = DataLoader(PlateDataset(manifest, tuple(size), include_native=model.native_roi),
                            batch_size=1, num_workers=2, pin_memory=True, collate_fn=collate)
        class Progress:
            def __iter__(self):
                for index, batch in enumerate(loader, 1):
                    yield batch
                    if index % 100 == 0 or index == args.count:
                        print(json.dumps({'scale': size, 'done': index, 'total': args.count}), flush=True)
        predictions = collect_predictions(model, Progress(), tokenizer, protocol=protocol)
        (output / f'predictions_{size[0]}.json').write_text(json.dumps(predictions, ensure_ascii=True))
        scales.append(predictions)
    predictions = fuse_predictions(scales[0], scales[1], protocol['text_score_weight'])
    (output / 'predictions.json').write_text(json.dumps(predictions, ensure_ascii=True))
    result = metrics(predictions, .8)
    result['by_source'] = {source: metrics([p for p in predictions if p['image_id'] in
                          {r['image_id'] for r in chosen if r['source'] == source}], .8) for source in sources}
    result.update(checkpoint_step=step, evaluation_domain='ID',
                  elapsed_seconds_shared_with_training=time.perf_counter()-start, tensorboard_written=False)
    (output / 'results.json').write_text(json.dumps({'configuration': config, 'metrics': result}, ensure_ascii=True, indent=2) + '\n')
    (output / 'COMPLETE.json').write_text(json.dumps({'status': 'complete', 'images': args.count, 'step': step, 'tensorboard_written': False})+'\n')
    print('RESULT ' + json.dumps(result, ensure_ascii=True), flush=True)
    print('COMPLETE ' + str(output), flush=True)


if __name__ == '__main__':
    main()
