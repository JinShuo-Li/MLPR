"""Freeze manually reviewed holdouts; never select examples using model outcomes."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from tools.validation_isolation import isolation_conflicts, read_manifest


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rectangle(box):
    a, b, c, d = box
    return [[a, b], [c, b], [c, d], [a, d]]


def reviewed_record(candidate, decision, energy=False):
    """Preserve physical unreadable plates; separate ambiguity from background."""
    if not all(decision.get(key) is True for key in
               ('scene_review_complete', 'crop_review_complete')):
        raise ValueError('Both visual review passes are required')
    if decision.get('model_predictions_seen') is not False:
        raise ValueError('Curation must precede model inspection')
    case = candidate['review_case'] if energy else candidate['case']
    objects, ignores = [], [rectangle(r['bbox']) for r in decision.get('ignore_regions', [])]
    originals = candidate['objects'] if energy else decision['objects']
    for index, original in enumerate(originals):
        obj = deepcopy(original)
        quad = obj['quad'] if energy else rectangle(obj['bbox'])
        if obj.get('reject_as_background'):
            continue
        if obj.get('ignore_detection'):
            ignores.append(quad)
            continue
        readable = obj['text_valid'] and index not in decision.get('unreadable_object_indices', [])
        objects.append({'quad': quad, 'quad_valid': energy,
                        'text': obj['text'] if readable else '', 'text_valid': bool(readable),
                        'type': -1, 'instance_id': str(index)})
    w, h = candidate['width'], candidate['height']
    for polygon in [o['quad'] for o in objects] + ignores:
        points = np.asarray(polygon)
        if (points.shape != (4, 2) or not np.isfinite(points).all()
                or (points < 0).any() or (points > [w, h]).any()
                or (np.ptp(points, axis=0) <= 0).any()):
            raise ValueError(f'Invalid native geometry: {case}: {polygon}')
    core = not ignores and all(o['text_valid'] for o in objects)
    return {'schema_version': '1.1', 'image_id': f'independent_v1/{case}',
            'image_path': candidate['image_path'], 'image_sha256': candidate['image_sha256'],
            'width': w, 'height': h, 'source': 'ccpd_green_control' if energy else 'lpds_held_out',
            'split': 'validation', 'coverage': 'reviewed_visible_outside_ignore',
            'background_supervision': True, 'objects': objects, 'ignore_polygons': ignores,
            'evaluation_role': 'same_source_green_control' if energy else
                               ('strict_core' if core else 'detection_supplement'),
            'capture_group': ('xiang_road_camera' if case in {'C001', 'C043', 'C128', 'C158'} else
                              'guangzhou_dashcam_20150511' if case in {'C028', 'C148'} else case),
            'review': {'reviewer': decision['reviewer'], 'scene_and_crop_verified': True,
                       'model_predictions_seen': False,
                       'geometry': 'source_quad_visually_checked' if energy else 'manual_axis_aligned_box'}}


def describe(records):
    objects = [o for r in records for o in r['objects']]
    return {'images': len(records), 'plates': len(objects),
            'readable_plates': sum(o['text_valid'] for o in objects),
            'unreadable_plates': sum(not o['text_valid'] for o in objects),
            'images_with_ignore_regions': sum(bool(r['ignore_polygons']) for r in records),
            'ignore_regions': sum(len(r['ignore_polygons']) for r in records),
            'empty_images': sum(not r['objects'] for r in records),
            'multi_plate_images': sum(len(r['objects']) > 1 for r in records),
            'plate_count_histogram': dict(sorted(Counter(str(len(r['objects'])) for r in records).items())),
            'readable_province_counts': dict(sorted(Counter(o['text'][0] for o in objects if o['text_valid']).items())),
            'unique_readable_identities': len({o['text'] for o in objects if o['text_valid']})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-dir', type=Path, default=Path('data/audits/independent_validation_v1'))
    parser.add_argument('--output', type=Path, default=Path('data/validation/independent_v1'))
    parser.add_argument('--training-manifest', type=Path, default=Path('data/manifests/project80/train.jsonl'))
    args = parser.parse_args()
    root, out = args.audit_dir, args.output
    if out.exists():
        raise FileExistsError('Use a new version/directory; never overwrite a frozen or partial holdout')
    load = lambda name: json.loads((root / name).read_text())
    decisions, energy_decisions = load('decisions.json'), load('energy_decisions.json')
    ledger = load('near_duplicate_decisions.json')
    fingerprints = {**load('visual_isolation_checks.json'), **load('energy_visual_isolation_checks.json')}
    records, provenance = [], []
    for energy, candidates, reviews in [(False, load('candidates.json'), decisions),
                                         (True, load('energy_candidates.json'), energy_decisions)]:
        for candidate in candidates:
            case = candidate['review_case'] if energy else candidate['case']
            review = reviews.get(case, {})
            if review.get('decision') != 'accept':
                continue
            flags = fingerprints[case]['flagged_training_indices']
            if flags and (ledger.get(case, {}).get('decision') != 'visually_distinct'
                          or ledger[case]['training_indices'] != flags):
                raise ValueError(f'Unresolved perceptual training match: {case}')
            records.append(reviewed_record(candidate, review, energy))
            provenance.append({'case': case, 'candidate': candidate, 'review': review,
                               'visual_isolation': fingerprints[case],
                               'near_duplicate_review': ledger.get(case)})
    source_root = Path('data/raw/finetune_sources/chinese_plate_1205/Chineselicenseplatepicture')
    source_files = sorted(p for p in source_root.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg'})
    reserved = sorted({digest(p) for p in source_files} |
                      {r['image_sha256'] for r in records if r['source'] == 'ccpd_green_control'})
    training = read_manifest(args.training_manifest)
    conflicts = isolation_conflicts(training, records, reserved)
    if conflicts:
        raise ValueError(f'Training overlap: {conflicts[:5]}')
    train_pixels = set(np.load(root / 'training_visual_fingerprints.npz')['pixel'])
    seen_pixels, seen_bytes, identities = {}, {}, defaultdict(set)
    for record in records:
        path = Path(record['image_path'])
        if digest(path) != record['image_sha256']:
            raise ValueError(f'Image changed: {path}')
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (record['height'], record['width']):
            raise ValueError(f'Image decode/size mismatch: {path}')
        pixel = hashlib.sha256(image.tobytes()).hexdigest()
        if pixel in train_pixels or pixel in seen_pixels or record['image_sha256'] in seen_bytes:
            raise ValueError(f'Decoded or raw duplicate: {record["image_id"]}')
        seen_pixels[pixel] = seen_bytes[record['image_sha256']] = record['image_id']
        for obj in record['objects']:
            if obj['text_valid']:
                identities[obj['text']].add(record['image_id'])
    duplicates = {text: sorted(ids) for text, ids in identities.items() if len(ids) > 1}
    if duplicates:
        raise ValueError(f'Cross-image identity duplicate: {duplicates}')
    out.mkdir(parents=True)
    (out / 'images').mkdir()
    for record in records:
        destination = out / 'images' / (record['image_id'].split('/')[-1] + '.jpg')
        shutil.copyfile(record['image_path'], destination)
        record['image_path'] = str(destination.resolve())
    lpds = [r for r in records if r['source'] == 'lpds_held_out']
    partitions = {'val_all.jsonl': lpds,
                  'val_core.jsonl': [r for r in lpds if r['evaluation_role'] == 'strict_core'],
                  'val_detection_supplement.jsonl': [r for r in lpds if r['evaluation_role'] == 'detection_supplement'],
                  'val_green_control.jsonl': [r for r in records if r['source'] == 'ccpd_green_control']}
    for name, rows in partitions.items():
        (out / name).write_text(''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in rows))
    (out / 'reserved_source_hashes.json').write_text(json.dumps(reserved, indent=2) + '\n')
    (out / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=True, indent=2) + '\n')
    stats = {'partitions': {name: describe(rows) for name, rows in partitions.items()},
             'total_unique_images': len(records), 'source_archive_images_reserved': len(source_files),
             'reviewed_lpds_candidates': len(decisions),
             'lpds_review_decisions': dict(Counter(d['decision'] for d in decisions.values())),
             'green_review_decisions': dict(Counter(d['decision'] for d in energy_decisions.values())),
             'training_images_checked': len(training), 'training_byte_identity_and_pixel_conflicts': 0,
             'cross_image_readable_identity_duplicates': 0,
             'perceptual_flag_pairs_visually_distinct': sum(len(v['training_indices']) for v in ledger.values()),
             'readable_targets_containing_unsupported_O': sum('O' in o['text'] for r in records for o in r['objects'] if o['text_valid']),
             'review_method': 'Single assistant visual review of each full scene and enlarged plate; no model outcomes used',
             'independence_scope': 'Known image bytes, decoded pixels, and verified readable identities against baseline training; not certified camera, pretraining, or unknown-identity independence'}
    (out / 'statistics.json').write_text(json.dumps(stats, ensure_ascii=True, indent=2) + '\n')
    names = list(partitions) + ['reserved_source_hashes.json', 'provenance.json', 'statistics.json']
    frozen = {'version': 'independent_v1', 'frozen_utc': datetime.now(timezone.utc).isoformat(),
              'training_manifest_sha256': digest(args.training_manifest),
              'manifest_sha256': {name: digest(out / name) for name in names},
              'image_sha256': {str(Path(r['image_path']).relative_to(out.resolve())): r['image_sha256'] for r in records},
              'audit_sha256': {p.name: digest(p) for p in root.glob('*.json')},
              'model_outcomes_used_for_curation': False,
              'policy': 'Do not edit v1, tune thresholds on it, or train on its identities/source archive. Corrections require a new version.'}
    (out / 'FROZEN.json').write_text(json.dumps(frozen, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
