"""Check curated validation identities and bytes before any subsequent training."""

import argparse
import hashlib
import json
from pathlib import Path


def one_edit_neighbor(text, reference, alphabet=None):
    """Conservatively quarantine labels within one edit of a training identity."""
    if text in reference:
        return text
    alphabet = set(''.join(reference)) if alphabet is None else alphabet
    for index in range(len(text)):
        removed = text[:index] + text[index + 1:]
        if removed in reference:
            return removed
        for char in alphabet:
            if char != text[index]:
                candidate = text[:index] + char + text[index + 1:]
                if candidate in reference:
                    return candidate
    for index in range(len(text) + 1):
        for char in alphabet:
            candidate = text[:index] + char + text[index:]
            if candidate in reference:
                return candidate
    return None


def read_manifest(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def isolation_conflicts(training, validation, reserved_source_hashes=()):
    labels = {o['text'] for r in validation for o in r['objects']
              if o.get('text_valid') and not o.get('ignore_detection')}
    hashes = {r['image_sha256'] for r in validation} | set(reserved_source_hashes)
    alphabet = set(''.join(labels)) | {char for record in training
                                     for obj in record['objects'] for char in obj.get('text', '')}
    forbidden = set(labels)
    for text in labels:
        for index in range(len(text)):
            forbidden.add(text[:index] + text[index + 1:])
            forbidden.update(text[:index] + char + text[index + 1:] for char in alphabet)
        for index in range(len(text) + 1):
            forbidden.update(text[:index] + char + text[index:] for char in alphabet)
    conflicts = []
    for record in training:
        reasons = []
        if record.get('image_sha256') in hashes:
            reasons.append('Reserved validation or held-out-source image bytes')
        for obj in record['objects']:
            text = obj.get('text', '')
            if text:
                if text in forbidden:
                    reasons.append('Identity at edit distance zero or one from a validation target')
                    break
        if reasons:
            conflicts.append({'image_id': record['image_id'], 'reasons': reasons})
    return conflicts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-manifest', required=True)
    parser.add_argument('--validation-dir', type=Path, default=Path('data/validation/independent_v1'))
    args = parser.parse_args()
    root = args.validation_dir
    frozen = json.loads((root / 'FROZEN.json').read_text())
    for name, digest in frozen['manifest_sha256'].items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f'Frozen validation manifest changed: {name}')
    for name, digest in frozen['image_sha256'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen validation image changed: {name}')
    validation = read_manifest(root / 'val_all.jsonl') + read_manifest(root / 'val_green_control.jsonl')
    reserved = json.loads((root / 'reserved_source_hashes.json').read_text())
    conflicts = isolation_conflicts(read_manifest(args.training_manifest), validation, reserved)
    print(json.dumps({'training_manifest': args.training_manifest, 'conflicts': len(conflicts),
                      'policy': 'Exact image bytes and conservative one-edit readable identities; entire source archive reserved.'}, indent=2))
    if conflicts:
        raise SystemExit('Training inputs overlap the reserved validation/source collection; filter them before training.')


if __name__ == '__main__':
    main()
