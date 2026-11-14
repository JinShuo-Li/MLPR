"""Freeze individually reviewed validation cases and publish an anonymous audit."""

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path


def main():
    root = Path('data/manifests/project80')
    selected, provenance, rows = [], [], []
    for name, prefix in [('val_preview_individual', 'P'), ('val_supplement', 'S')]:
        directory = Path('data/audits') / name
        records = json.loads((directory / 'records.json').read_text())
        decisions = json.loads((directory / 'decisions.json').read_text())
        if set(decisions) != {str(i) for i in range(len(records))}:
            raise ValueError('Every candidate requires an individual review decision')
        for i, original in enumerate(records):
            decision = decisions[str(i)]
            case = f'{prefix}{i:03d}'
            rows.append(f"| {case} | {original['source']} | {decision['decision']} | "
                        f"{decision.get('reason', decision.get('notes', ''))} |")
            if decision['decision'] != 'accept':
                continue
            if not decision['detection_complete']:
                raise ValueError('Accepted detection annotations must be complete')
            record = copy.deepcopy(original)
            for index in decision.get('ocr_mask_indices', []):
                record['objects'][index]['text_valid'] = False
                record['objects'][index]['review_ocr_mask_reason'] = 'Transcript not independently verifiable'
            record['review_case'] = case
            record['review_policy'] = 'Visible plate coverage inspected; uncertain transcripts masked'
            selected.append(record)
            provenance.append({'case': case, 'image_id': record['image_id'], 'decision': decision})
    pool_ids = {json.loads(line)['image_id'] for line in (root / 'val_pool.jsonl').read_text().splitlines()}
    assert all(r['image_id'] in pool_ids for r in selected)
    paths = [r['image_path'] for r in selected]
    assert len(paths) == len(set(paths))
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    image_hashes = {digest(p) for p in paths}
    assert len(image_hashes) == len(selected)
    identities = {o['text'] for r in selected for o in r['objects'] if o['text_valid']}
    path_set = set(paths)
    for split in ['train', 'test_pool']:
        for line in (root / f'{split}.jsonl').open():
            r = json.loads(line)
            assert r['image_path'] not in path_set
            assert r['image_sha256'] not in image_hashes
            assert not identities.intersection(o['text'] for o in r['objects'] if o['text_valid'])
    output = root / 'val_reviewed.jsonl'
    output.write_text(''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in selected))
    counts = Counter(r['source'] for r in selected)
    summary = {'images': len(selected), 'plates': sum(len(r['objects']) for r in selected),
               'ocr_eligible': sum(o['text_valid'] for r in selected for o in r['objects']),
               'multi_plate_images': sum(len(r['objects']) > 1 for r in selected),
               'sources': dict(counts), 'manifest_sha256': digest(output),
               'reviewed_candidates': len(rows), 'excluded_candidates': len(rows) - len(selected),
               'train_and_test_plate_identity_overlap': 0,
               'train_and_test_exact_image_overlap': 0,
               'unique_image_hashes': len(image_hashes)}
    (root / 'val_reviewed.audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    Path('data/audits/val_reviewed_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    report = Path('reports/annotation_review'); report.mkdir(parents=True, exist_ok=True)
    (report / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (report / 'README.md').write_text(
        '# Individually Reviewed Periodic Validation Pool\n\n'
        'All 95 original preview images and 68 seeded supplemental validation candidates were '
        'inspected individually using the full scene, source geometry, and rectified plate crops. '
        'Model predictions and scores were not used to select cases. Supplemental candidates '
        'come only from the existing project validation holdout (seed 20261114).\n\n'
        f"The frozen pool contains {summary['images']} images, {summary['plates']} plates, "
        f"{summary['ocr_eligible']} OCR-eligible plates, and {summary['multi_plate_images']} multi-plate images. "
        'Blur, night scenes, obliqueness, color cast, and glare are retained. Unverifiable full '
        'transcripts are masked only for OCR; their detection targets remain. Images with visible '
        'missing annotations, misplaced geometry, or uncertain scene completeness are excluded. '
        'No missing plates were silently treated as background.\n\n'
        'This is a manually reviewed diagnostic pool, not a representative benchmark. Coverage '
        'means visible plate regions under visual inspection; fully occluded/off-image plates do '
        'not count. Very small ambiguous regions can still escape inspection. Multiple views of '
        'the same vehicle may occur within validation, so images are not statistically independent. '
        'Training and test plate identities remain disjoint. Original source split names in image '
        'IDs do not replace the project holdout membership check.\n\n'
        'The manifest and identifying review cards remain in ignored local data directories. '
        'Its SHA256 and aggregate counts are in summary.json. New TensorBoard scalars use '
        '`validation_reviewed/`; old `validation/` curves remain historical and must not be joined. '
        'Changing the pool also resets best-checkpoint selection and threshold calibration.\n\n'
        '| Case | Source | Decision | Visual finding |\n| --- | --- | --- | --- |\n'
        + '\n'.join(rows) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
