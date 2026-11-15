"""Protect fixed benchmark membership and cross-system coordinate scoring."""

import hashlib
import json

import numpy as np
import pytest

from tools.benchmark_protocol import ground_truth, load_frozen_benchmark, normalize_box
from tools.restore_id_benchmark import restore


def test_original_pixel_box_and_gt_agree_on_rounded_padded_canvas():
    row = {'width': 1001, 'height': 333, 'objects': [
        {'quad': [[100, 20], [900, 20], [900, 300], [100, 300]], 'text': 'AB12345', 'text_valid': True}]}
    expected = [500 / 1001, 160 * 298 / 333 / 512, 800 / 1001, 280 * 298 / 333 / 512]
    np.testing.assert_allclose(normalize_box([100, 20, 900, 300], 1001, 333), expected, atol=1e-8)
    np.testing.assert_allclose(ground_truth(row)[0]['box'], expected, atol=1e-7)


def test_restore_preserves_original_order_and_rejects_label_changes(tmp_path):
    rows = [{'image_id': 'second', 'image_sha256': 'b', 'objects': [{'text': 'B'}]},
            {'image_id': 'first', 'image_sha256': 'a', 'objects': [{'text': 'A'}]}]
    encode = lambda records: ''.join(json.dumps(r, ensure_ascii=True) + '\n' for r in records).encode()
    source = tmp_path / 'pool.jsonl'
    source.write_bytes(encode(rows[::-1]))
    index = tmp_path / 'hashes.txt'
    index.write_text('b\na\n')
    manifest = tmp_path / 'frozen.jsonl'
    sha = lambda payload: hashlib.sha256(payload).hexdigest()
    config = {'source_pool': str(source), 'source_pool_sha256': sha(source.read_bytes()),
              'ordered_image_hashes': str(index), 'ordered_image_hashes_sha256': sha(index.read_bytes()),
              'local_manifest': str(manifest), 'manifest_sha256': sha(encode(rows)), 'images': 2}
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    restore(config_path)
    assert load_frozen_benchmark(config_path)[1] == rows
    manifest.chmod(0o644)
    changed = [{**rows[0], 'objects': [{'text': 'CHANGED'}]}, rows[1]]
    manifest.write_bytes(encode(changed))
    with pytest.raises(ValueError, match='contents changed'):
        load_frozen_benchmark(config_path)
    with pytest.raises(ValueError, match='will not be overwritten'):
        restore(config_path)
