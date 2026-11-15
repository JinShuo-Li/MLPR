"""Integrity checks and shared coordinate conversion for the frozen ID benchmark."""

import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen_benchmark(config='configs/benchmarks/id_test_1000_v1.json'):
    config = json.loads(Path(config).read_text())
    manifest = Path(config['local_manifest'])
    hashfile = Path(config['ordered_image_hashes'])
    if sha256(manifest) != config['manifest_sha256'] or sha256(hashfile) != config['ordered_image_hashes_sha256']:
        raise ValueError('Frozen benchmark contents changed.')
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if len(rows) != config['images'] or [r['image_sha256'] for r in rows] != hashfile.read_text().splitlines():
        raise ValueError('Frozen benchmark membership or ordering changed.')
    if len({r['image_id'] for r in rows}) != len(rows) or len({r['image_sha256'] for r in rows}) != len(rows):
        raise ValueError('Frozen benchmark has duplicate members.')
    return config, rows


def normalize_box(xyxy, width, height, canvas=(512, 896)):
    """Map original-pixel bounds to the exact rounded, bottom/right-padded canvas."""
    oh, ow = canvas
    scale = min(oh / height, ow / width)
    sx, sy = round(width * scale) / width / ow, round(height * scale) / height / oh
    x1, y1, x2, y2 = xyxy
    return [(x1 + x2) * .5 * sx, (y1 + y2) * .5 * sy, (x2 - x1) * sx, (y2 - y1) * sy]


def ground_truth(row, canvas=(512, 896)):
    oh, ow = canvas
    w, h = row['width'], row['height']
    scale = min(oh / h, ow / w)
    factors = np.array([round(w * scale) / w / ow, round(h * scale) / h / oh], dtype=np.float32)
    targets = []
    for obj in row['objects']:
        if obj.get('ignore_detection', False):
            continue
        points = np.asarray(obj['quad'], dtype=np.float32) * factors
        a, b = points.min(axis=0), points.max(axis=0)
        targets.append({'box': np.concatenate(((a + b) / 2, b - a)).tolist(),
                        'text': obj['text'], 'readable': bool(obj['text_valid'])})
    return targets
