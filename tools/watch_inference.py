"""Evaluate new checkpoints in spare VRAM without restarting training."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from lpr.evaluate import metrics
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer
from lpr.inference import collect_protocol_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.12)
    run = Path('runs/mixed_pilot')
    protocol = json.loads((run / 'inference_protocol.json').read_text())
    manifest = Path('data/manifests/project80/val_reviewed.jsonl')
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == protocol['manifest_sha256']
    last_step = -1
    last_version = None
    while True:
        status = json.loads((run / 'orchestration.json').read_text())
        if status['phase'] in ['failed', 'complete']:
            break
        version = (run / 'last.pt').stat().st_mtime_ns
        if version == last_version and not args.once:
            time.sleep(15)
            continue
        last_version = version
        state = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
        step = state['step']
        output = run / f"inference_{protocol['protocol_id']}_step_{step:06d}.json"
        if step != last_step and not output.exists():
            model = PlateModel(len(state['vocabulary']['characters']) + 4, pretrained=False,
                               **state['model_config']).cuda()
            model.load_state_dict(state['model']); model.eval()
            tokenizer = Tokenizer(**state['vocabulary'])
            del state
            control = {'image_size': [512, 896], 'beam_width': 1, 'crop_margins': [0.],
                       'batch_size': 1, 'region_batch_size': 8, 'text_score_weight': 0., 'threshold': .9}
            result = {'step': step, 'protocol': protocol, 'threshold_policy': 'Fixed settings selected at step 4000; no checkpoint-specific tuning'}
            writer = SummaryWriter(str(run / 'tensorboard'))
            enhanced_tag = 'validation_multiscale_fixed' if protocol.get('scales') else 'validation_enhanced_fixed'
            for tag, settings in [('validation_inference_control', control), (enhanced_tag, protocol)]:
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                records = collect_protocol_predictions(model, manifest, tokenizer, settings)
                torch.cuda.synchronize()
                values = metrics(records, settings['threshold'])
                values.update(step=step, elapsed_seconds_with_concurrent_training=time.perf_counter() - start,
                              peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
                result[tag] = values
                for key, value in values.items():
                    if isinstance(value, (int, float)):
                        writer.add_scalar(f'{tag}/{key}', value, step)
                (run / f'{tag}_step_{step:06d}.predictions.json').write_text(json.dumps(records, ensure_ascii=True))
                del records
            writer.close()
            output.write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps(result), flush=True)
            del model
            torch.cuda.empty_cache()
        else:
            del state
        last_step = step
        if args.once or step >= 20000:
            break
        status = json.loads((run / 'orchestration.json').read_text())
        if status['phase'] in ['failed', 'complete']:
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
