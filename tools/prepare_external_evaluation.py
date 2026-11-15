"""Prepare complete external evaluation inputs without modifying training data."""

import hashlib
import json
from pathlib import Path

import cv2
import lmdb
import numpy as np


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2) + '\n')


def main():
    output = Path('data/manifests/external_evaluation'); output.mkdir(parents=True, exist_ok=True)
    vocab = set(json.loads(Path('data/manifests/project80/vocabulary.json').read_text())['characters'])
    images = Path('data/derived/external_crop_images'); images.mkdir(parents=True, exist_ok=True)
    crops = []
    for split in ['train', 'val']:
        source = Path('data/raw/finetune_sources/chinese_rec_2025') / split
        env = lmdb.open(str(source), readonly=True, lock=False, readahead=False)
        with env.begin() as transaction:
            for i in range(1, int(transaction.get(b'num-samples')) + 1):
                raw = transaction.get(f'image-{i:09d}'.encode())
                text = transaction.get(f'label-{i:09d}'.encode()).decode('utf-8')
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f'Cannot decode upstream {split}:{i}')
                h, w = image.shape[:2]
                path = images / f'{split}_{i:05d}.jpg'
                path.write_bytes(raw)
                crops.append({'image_id': f'external_crop_2025/{split}/{i:05d}', 'image_path': str(path.resolve()),
                              'image_sha256': hashlib.sha256(raw).hexdigest(), 'width': w, 'height': h,
                              'source': 'external_crop_2025', 'split': 'external_evaluation', 'upstream_split': split,
                              'coverage': 'provided_plate_crop', 'background_supervision': False, 'ignore_polygons': [],
                              'objects': [{'quad': [[0,0],[w,0],[w,h],[0,h]], 'quad_valid': False,
                                           'geometry_role': 'Input crop extent, not annotated plate corners',
                                           'text': text, 'text_valid': bool(text and set(text) <= vocab),
                                           'type': -1, 'instance_id': '0'}]})
        env.close()
    assert len(crops) == 12590
    (output / 'crop_2025_all.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in crops))
    summary = {'crop_images': len(crops),
               'crop_unique_label_strings': len({r['objects'][0]['text'] for r in crops}),
               'crop_geometry_policy': 'Only text/count metrics are valid; input extent is not plate-box GT',
               'filtering': 'No blur, confidence, or difficulty filtering; no source-split subsampling'}
    write_json(output / 'preparation.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
