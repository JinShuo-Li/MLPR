"""Evaluate the supplied frozen benchmark without changing weights or labels."""

import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from lpr.evaluate import metrics
from lpr.inference import collect_protocol_predictions
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer
from tools.evaluate_external import crop_metrics
from tools.prepare_dataset import parse_ccpd


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    root = Path('data/raw/user_benchmark/benchmark_data')
    output = Path('runs/user_benchmark_step15000'); output.mkdir(parents=True, exist_ok=True)
    labels = read_csv(root / 'ground_truth.csv')
    sources = {r['image']: r for r in read_csv(root / 'sources.csv')}
    integrity = {r['image']: r for r in read_csv(root / 'sha256_manifest.csv')}
    assert len(labels) == len(sources) == len(integrity) == 50
    assert len({r['plate'] for r in labels}) == 50
    assert {r['image'] for r in labels} == {p.name for p in (root / 'images').glob('*.jpg')}
    manifest_records = []; geometry_ids = set(); metadata = {}
    for label in labels:
        name = label['image']; path = root / 'images' / name
        raw = path.read_bytes(); sha = hashlib.sha256(raw).hexdigest()
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        h, w = image.shape[:2]; expected = integrity[name]
        assert sha == expected['sha256'] and len(raw) == int(expected['file_size'])
        assert (w, h) == (int(expected['width']), int(expected['height']))
        source = sources[name]
        if label['label_source'] == 'official_annotation':
            obj = parse_ccpd(Path(source['original_filename']))[0]
            obj['quad_valid'] = True; geometry_ids.add('user_benchmark/' + name)
        else:
            obj = {'quad': [[0, 0], [w, 0], [w, h], [0, h]], 'quad_valid': False}
        # Benchmark CSV is authoritative; filename geometry never overrides text.
        obj.update(text=label['plate'], text_valid=True, type=-1, instance_id='0')
        image_id = 'user_benchmark/' + name
        metadata[image_id] = {**label, 'sha256': sha, 'source_dataset': source['dataset_name'],
                              'training_image_hash_overlap': False, 'training_label_overlap': False}
        manifest_records.append({'image_id': image_id, 'image_path': str(path.resolve()),
                                 'image_sha256': sha, 'width': w, 'height': h, 'objects': [obj],
                                 'source': 'user_benchmark', 'coverage': 'target_only',
                                 'background_supervision': False, 'ignore_polygons': []})
    hash_lookup = {m['sha256']: m for m in metadata.values()}
    label_lookup = {m['plate']: m for m in metadata.values()}
    with Path('data/manifests/project80/train.jsonl').open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get('image_sha256') in hash_lookup:
                hash_lookup[record['image_sha256']]['training_image_hash_overlap'] = True
            for obj in record['objects']:
                if obj.get('text') in label_lookup:
                    label_lookup[obj['text']]['training_label_overlap'] = True
    manifest = output / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in manifest_records))
    state = torch.load('checkpoints/base_step_015000.pt', map_location='cpu', weights_only=False)
    tokenizer = Tokenizer(**state['vocabulary'])
    model = PlateModel(len(tokenizer), pretrained=False, **state['model_config']).cuda().eval()
    model.load_state_dict(state['model']); step = state['step']; del state
    protocol = json.loads(Path('configs/inference_reviewed.json').read_text())
    start = time.perf_counter()
    records = collect_protocol_predictions(model, str(manifest), tokenizer, protocol)
    elapsed = time.perf_counter() - start
    (output / 'predictions.json').write_text(json.dumps(records, ensure_ascii=True))
    threshold = protocol['threshold']
    result = crop_metrics(records, threshold)
    for field in ['category', 'plate_type', 'source_dataset']:
        result['by_' + field] = {value: crop_metrics([r for r in records if metadata[r['image_id']][field] == value], threshold)
                                for value in sorted({m[field] for m in metadata.values()})}
    result['overlap_groups'] = {}
    for name, predicate in [
        ('seen_training_image_bytes', lambda m: m['training_image_hash_overlap']),
        ('seen_training_label', lambda m: m['training_label_overlap']),
        ('no_known_training_label_or_byte_overlap', lambda m: not m['training_label_overlap'] and not m['training_image_hash_overlap'])]:
        group = [r for r in records if predicate(metadata[r['image_id']])]
        result['overlap_groups'][name] = crop_metrics(group, threshold) if group else {'images': 0}
    result['official_geometry_subset'] = metrics([r for r in records if r['image_id'] in geometry_ids], threshold)
    result.update(checkpoint_step=step, protocol=protocol, weights_updated=False,
                  threshold_tuned_on_benchmark=False, all_image_hashes_and_dimensions_verified=True,
                  elapsed_seconds_with_concurrent_training=elapsed,
                  evaluation_scope='All 50 full images. Primary metric is top-ranked accepted target-transcript accuracy. Any accepted match is secondary, not GT-based selection. No exhaustive scene/count annotation is certified.',
                  geometry_scope='Only 26 official-geometry targets; not a fully annotated scene benchmark. No geometry metrics apply to the remaining 24 images.',
                  overlap_limit='Exact labels and source byte hashes cannot establish vehicle or near-duplicate independence.')
    per_image = []
    for record in records:
        accepted = sorted([p for p in record['pred'] if p['score'] >= threshold], key=lambda p: p['score'], reverse=True)
        meta = metadata[record['image_id']]
        per_image.append({**meta, 'top1_prediction': accepted[0]['text'] if accepted else '',
                          'top1_correct': bool(accepted and accepted[0]['text'] == meta['plate']),
                          'any_accepted_correct': any(p['text'] == meta['plate'] for p in accepted),
                          'accepted_predictions': [{'text': p['text'], 'score': p['score']} for p in accepted]})
    with Path('checkpoints/base_step_015000.pt').open('rb') as stream:
        checkpoint_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    result['fingerprints'] = {
        'checkpoint_sha256': checkpoint_sha,
        'archive_sha256': hashlib.sha256(Path('benchmark_data.zip').read_bytes()).hexdigest(),
        'ground_truth_csv_sha256': hashlib.sha256((root / 'ground_truth.csv').read_bytes()).hexdigest(),
        'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
    wrong = [r for r in per_image if not r['top1_correct']]
    result['error_summary'] = {
        'incorrect_images': len(wrong),
        'province_only_errors': sum(r['plate'][1:] == r['top1_prediction'][1:] for r in wrong),
        'label_policy': 'Frozen CSV labels unchanged. No image was removed or replaced.'}
    (output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=True, indent=2) + '\n')
    (output / 'per_image.json').write_text(json.dumps(per_image, ensure_ascii=True, indent=2) + '\n')
    with SummaryWriter(str(output / 'tensorboard')) as writer:
        for key in ['top1_exact_accuracy', 'any_accepted_prediction_exact_accuracy', 'top1_character_error_rate']:
            writer.add_scalar('user_benchmark/' + key, result[key], step)
        for category, value in result['by_category'].items():
            writer.add_scalar('user_benchmark/category/' + category, value['top1_exact_accuracy'], step)
    print(json.dumps({k: v for k, v in result.items() if k in ['images', 'top1_exact_accuracy', 'any_accepted_prediction_exact_accuracy', 'correct_top1_images', 'no_accepted_output_images', 'multiple_accepted_output_images', 'overlap_groups']}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
