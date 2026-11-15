"""Restore the exact frozen ID manifest from the public ordered hash index."""

import argparse
import hashlib
import json
from pathlib import Path

from tools.benchmark_protocol import load_frozen_benchmark, sha256


def restore(config_path):
    config = json.loads(Path(config_path).read_text())
    source = Path(config['source_pool'])
    if sha256(source) != config['source_pool_sha256']:
        raise ValueError('Source pool changed; restore the recorded pool before reconstructing labels.')
    index = Path(config['ordered_image_hashes'])
    if sha256(index) != config['ordered_image_hashes_sha256']:
        raise ValueError('Ordered hash index changed.')
    pool = {}
    for line in source.read_text().splitlines():
        row = json.loads(line)
        key = row['image_sha256']
        if key in pool:
            raise ValueError('The source pool contains duplicate byte hashes.')
        pool[key] = row
    rows = [pool[key] for key in index.read_text().splitlines()]
    payload = ''.join(json.dumps(row, ensure_ascii=True) + '\n' for row in rows).encode()
    if hashlib.sha256(payload).hexdigest() != config['manifest_sha256']:
        raise ValueError('Restored labels or serialization differ from the frozen manifest.')
    destination = Path(config['local_manifest'])
    if destination.exists():
        if destination.read_bytes() != payload:
            raise ValueError('An existing manifest differs; it will not be overwritten.')
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(payload)
        destination.chmod(0o444)
    load_frozen_benchmark(config_path)
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/benchmarks/id_test_1000_v1.json')
    args = parser.parse_args()
    print(restore(args.config))


if __name__ == '__main__':
    main()
