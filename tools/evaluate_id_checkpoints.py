"""Evaluate archived best/final checkpoints on the immutable ID-1000 benchmark."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from lpr.data import PlateDataset, collate
from lpr.evaluate import collect_predictions, metrics
from lpr.inference import fuse_predictions
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer
from tools.benchmark_protocol import load_frozen_benchmark, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads((args.archive / 'upload_receipt.json').read_text())
    if not receipt['remote_sizes_and_sha256_verified']:
        raise ValueError('Both checkpoint uploads must be verified before evaluation.')
    benchmark, rows = load_frozen_benchmark()
    for row in rows:
        if sha256(row['image_path']) != row['image_sha256']:
            raise ValueError('A frozen benchmark image changed: ' + row['image_id'])
    protocol = json.loads(Path('configs/inference_reviewed.json').read_text())
    protocol.update(batch_size=1, region_batch_size=8, threshold=.8)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {'benchmark': benchmark, 'protocol': protocol,
               'upload_revision': receipt['revision'], 'results': {},
               'tensorboard_written': False, 'threshold_tuned': False}
    for checkpoint in receipt['checkpoints']:
        name = Path(checkpoint['file']).stem
        path = args.archive / checkpoint['file']
        if sha256(path) != checkpoint['sha256']:
            raise ValueError('Archived checkpoint digest changed.')
        output = args.output / name
        output.mkdir()
        config = {'checkpoint': checkpoint, 'benchmark': benchmark, 'protocol': protocol,
                  'upload_revision': receipt['revision'], 'tensorboard_written': False,
                  'threshold_tuned': False, 'weights_updated': False,
                  'started_at_utc': datetime.now(timezone.utc).isoformat()}
        (output / 'configuration.json').write_text(json.dumps(config, indent=2) + '\n')
        state = torch.load(path, map_location='cpu', weights_only=False)
        tokenizer = Tokenizer(**state['vocabulary'])
        model = PlateModel(len(tokenizer), pretrained=False, **state['model_config']).cuda().eval()
        model.load_state_dict(state['model'])
        del state
        start = time.perf_counter()
        scales = []
        for size in protocol['scales']:
            loader = DataLoader(PlateDataset(benchmark['local_manifest'], tuple(size),
                                            include_native=model.native_roi),
                                batch_size=1, num_workers=2, pin_memory=True, collate_fn=collate)

            class Progress:
                def __iter__(self):
                    for index, batch in enumerate(loader, 1):
                        yield batch
                        if index % 100 == 0:
                            print(json.dumps({'checkpoint': name, 'scale': size,
                                              'done': index, 'total': len(rows)}), flush=True)

            predictions = collect_predictions(model, Progress(), tokenizer, protocol=protocol)
            if [r['image_id'] for r in predictions] != [r['image_id'] for r in rows]:
                raise ValueError('Prediction membership or ordering changed.')
            (output / f'predictions_{size[0]}.json').write_text(json.dumps(predictions, ensure_ascii=True))
            scales.append(predictions)
        predictions = fuse_predictions(scales[0], scales[1], protocol['text_score_weight'])
        (output / 'predictions.json').write_text(json.dumps(predictions, ensure_ascii=True))
        result = metrics(predictions, protocol['threshold'])
        source_ids = {source: {row['image_id'] for row in rows if row['source'] == source}
                      for source in {row['source'] for row in rows}}
        result['by_source'] = {source: metrics([r for r in predictions if r['image_id'] in ids],
                                             protocol['threshold']) for source, ids in source_ids.items()}
        result.update(checkpoint_step=checkpoint['step'], cumulative_step=checkpoint['cumulative_step'],
                      elapsed_seconds=time.perf_counter()-start, evaluation_domain='ID')
        (output / 'results.json').write_text(json.dumps({'configuration': config, 'metrics': result}, indent=2)+'\n')
        (output / 'COMPLETE.json').write_text(json.dumps({'status': 'complete', 'images': len(rows)})+'\n')
        summary['results'][name] = result
        (args.output / 'comparison.json').write_text(json.dumps(summary, indent=2)+'\n')
        print('COMPLETE ' + name, flush=True)
        del model, scales, predictions
        torch.cuda.empty_cache()
    (args.output / 'COMPLETE.json').write_text(json.dumps({'status': 'complete', 'images_per_checkpoint': len(rows),
                                                         'checkpoints': list(summary['results'])})+'\n')


if __name__ == '__main__':
    main()
