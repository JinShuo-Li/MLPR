"""Score the frozen holdout using a fixed protocol and explicit ignore regions."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch

from lpr.evaluate import metrics
from lpr.geometry import box_iou, cxcywh_to_xyxy
from lpr.inference import collect_protocol_predictions
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer
from tools.validation_isolation import read_manifest


def write_tensorboard(result, output, step):
    from torch.utils.tensorboard import SummaryWriter
    with SummaryWriter(str(Path(output) / 'tensorboard')) as writer:
        for partition, values in result.items():
            for threshold in ['0.5', '0.8']:
                for name, value in values[threshold].items():
                    if isinstance(value, (int, float)):
                        writer.add_scalar(f'{partition}/threshold_{threshold}/{name}', value, step)


def remove_ignored_predictions(records, annotations, image_size):
    """Ignore IoA >= .5; protect every regular-GT IoU >= .5 prediction, including duplicates."""
    rows = deepcopy(records)
    lookup = {r['image_id']: r for r in annotations}
    if len(lookup) != len(rows) or {r['image_id'] for r in rows} != set(lookup):
        raise ValueError('Prediction/annotation membership mismatch')
    oh, ow = image_size
    for row in rows:
        annotation = lookup[row['image_id']]
        w, h = annotation['width'], annotation['height']
        scale = min(oh / h, ow / w)
        nw, nh = round(w * scale), round(h * scale)
        ignore = []
        for polygon in annotation['ignore_polygons']:
            points = torch.tensor(polygon, dtype=torch.float32) * torch.tensor([nw / w / ow, nh / h / oh])
            ignore.append(torch.cat((points.amin(0), points.amax(0))))
        row['ignored_predictions'] = []
        if not ignore or not row['pred']:
            continue
        regions = torch.stack(ignore)
        boxes = cxcywh_to_xyxy(torch.tensor([p['box'] for p in row['pred']]))
        gt = cxcywh_to_xyxy(torch.tensor([g['box'] for g in row['gt']]).reshape(-1, 4))
        protected = (box_iou(boxes, gt)[0] >= .5).any(1)
        lo = torch.maximum(boxes[:, None, :2], regions[None, :, :2])
        hi = torch.minimum(boxes[:, None, 2:], regions[None, :, 2:])
        intersection = (hi - lo).clamp(min=0).prod(-1)
        area = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(-1).clamp(min=1e-12)
        ignored = (intersection / area[:, None] >= .5).any(1) & ~protected
        row['ignored_predictions'] = [p for p, flag in zip(row['pred'], ignored) if flag]
        row['pred'] = [p for p, flag in zip(row['pred'], ignored) if not flag]
    return rows


def verify_frozen(root):
    frozen = json.loads((root / 'FROZEN.json').read_text())
    for name, expected in {**frozen['manifest_sha256'], **frozen['image_sha256']}.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen artifact changed: {name}')
    return frozen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--validation-dir', type=Path, default=Path('data/validation/independent_v1'))
    parser.add_argument('--protocol', type=Path, default=Path('configs/inference_reviewed.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--region-batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a fresh output directory')
    frozen = verify_frozen(args.validation_dir)
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    tokenizer = Tokenizer(**state['vocabulary'])
    model = PlateModel(len(tokenizer), pretrained=False, **state['model_config']).cuda().eval()
    model.load_state_dict(state['model'])
    step = state['step']
    del state
    protocol = json.loads(args.protocol.read_text())
    protocol.update(batch_size=args.batch_size, region_batch_size=args.region_batch_size)
    args.output.mkdir(parents=True)
    signature = {'checkpoint': args.checkpoint, 'checkpoint_step': step,
                 'checkpoint_sha256': hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                 'freeze_sha256': hashlib.sha256((args.validation_dir / 'FROZEN.json').read_bytes()).hexdigest(),
                 'frozen_utc': frozen['frozen_utc'], 'protocol': protocol,
                 'thresholds': [.5, .8], 'threshold_selection': 'Historical .5 and final-run .8; fixed before holdout scoring',
                 'weights_updated': False, 'holdout_used_for_calibration': False}
    (args.output / 'configuration.json').write_text(json.dumps(signature, indent=2) + '\n')
    result = {}
    for name in ['val_all', 'val_green_control']:
        manifest = args.validation_dir / (name + '.jsonl')
        raw = collect_protocol_predictions(model, str(manifest), tokenizer, protocol)
        (args.output / (name + '.raw_predictions.json')).write_text(json.dumps(raw, ensure_ascii=True))
        rows = remove_ignored_predictions(raw, read_manifest(manifest), protocol['scales'][0])
        (args.output / (name + '.scored_predictions.json')).write_text(json.dumps(rows, ensure_ascii=True))
        groups = {name: rows}
        if name == 'val_all':
            for part in ['val_core', 'val_detection_supplement']:
                ids = {r['image_id'] for r in read_manifest(args.validation_dir / (part + '.jsonl'))}
                groups[part] = [r for r in rows if r['image_id'] in ids]
        for part, group in groups.items():
            result[part] = {str(threshold): metrics(group, threshold) for threshold in [.5, .8]}
            result[part]['ignored_predictions_above_threshold'] = {
                str(t): sum(p['score'] >= t for r in group for p in r['ignored_predictions']) for t in [.5, .8]}
        print(f'Completed {name}: {len(rows)} images', flush=True)
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    write_tensorboard(result, args.output, step)
    (args.output / 'COMPLETE.json').write_text(json.dumps({'checkpoint_step': step, 'holdout_version': 'independent_v1'}) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
