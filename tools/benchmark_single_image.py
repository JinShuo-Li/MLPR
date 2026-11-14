"""Measure warm single-image CPU/GPU latency for the selected inference protocol."""

import argparse
import contextlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from lpr.inference import decode_regions, fuse_predictions
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer


@torch.inference_mode()
def infer(model, path, tokenizer, protocol, device):
    if device == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    results = []
    for oh, ow in protocol['scales']:
        h, w = image.shape[:2]
        scale = min(oh / h, ow / w)
        nh, nw = round(h * scale), round(w * scale)
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        canvas = np.zeros((oh, ow, 3), dtype=np.float32)
        canvas[:nh, :nw] = (resized.astype(np.float32) / 255 - np.array([.485, .456, .406])) / np.array([.229, .224, .225])
        valid = np.zeros((oh, ow), dtype=bool); valid[:nh, :nw] = True
        inputs = torch.from_numpy(canvas).permute(2, 0, 1)[None].to(device)
        masks = torch.from_numpy(valid)[None].to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else contextlib.nullcontext():
            outputs = model(inputs, masks)
            scores = outputs['logits'].float().softmax(-1)[..., 1]
            bi, qi = (scores >= .05).nonzero(as_tuple=True)
            texts, confidence, truncated = decode_regions(model, outputs, bi, qi, tokenizer, protocol)
        predictions = []
        for q, text, conf, hit in zip(qi.tolist(), texts, confidence, truncated):
            score = float(scores[0, q])
            predictions.append({'box': outputs['boxes'][0, q].float().cpu().tolist(),
                                'text': text, 'text_confidence': conf, 'query': q,
                                'detection_score': score, 'score': score,
                                'length_limit_hit': hit})
        results.append([{'image_id': 'benchmark', 'gt': [], 'pred': predictions}])
    fused = fuse_predictions(results[0], results[1], protocol['text_score_weight'])
    accepted = [p for p in fused[0]['pred'] if p['score'] >= protocol['threshold']]
    if device == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000, len(accepted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.12)
    start = time.perf_counter()
    state = torch.load('runs/inference_ablation/checkpoint_4000.pt', map_location='cpu', weights_only=False)
    model = PlateModel(len(state['vocabulary']['characters']) + 4, pretrained=False, **state['model_config']).to(args.device)
    model.load_state_dict(state['model']); model.eval()
    tokenizer = Tokenizer(**state['vocabulary']); del state
    if args.device == 'cuda':
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    protocol = json.loads(Path('configs/inference_reviewed.json').read_text())
    records = [json.loads(line) for line in Path('data/manifests/project80/val_reviewed.jsonl').read_text().splitlines()]
    cases = {}
    for record in records:
        cases.setdefault(record['source'], record)
    first_ms, _ = infer(model, next(iter(cases.values()))['image_path'], tokenizer, protocol, args.device)
    measurements = []
    for repeat in range(args.repeats):
        for source, record in cases.items():
            ms, count = infer(model, record['image_path'], tokenizer, protocol, args.device)
            measurements.append({'source': source, 'repeat': repeat, 'milliseconds': ms,
                                 'accepted_predictions': count, 'gt_plate_count_for_stratum_only': len(record['objects'])})
            print(json.dumps(measurements[-1]), flush=True)
    latency = [m['milliseconds'] for m in measurements]
    result = {'device': args.device, 'threads': args.threads, 'checkpoint_step': 4000,
              'precision': 'BF16 autocast' if args.device == 'cuda' else 'FP32',
              'concurrent_training': True, 'batch_size': 1, 'unique_images': len(cases),
              'model_load_seconds': load_seconds, 'first_inference_ms': first_ms,
              'median_ms': float(np.median(latency)), 'p90_ms': float(np.percentile(latency, 90)),
              'min_ms': min(latency), 'max_ms': max(latency), 'measurements': measurements,
              'timing_scope': 'Image decode, preprocessing, transfers, both scales, beam-3 OCR, cross-scale fusion, thresholding; excludes model load and metric calculation.'}
    output = Path(f'runs/inference_ablation/latency_{args.device}_{args.threads}threads.json')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print('SUMMARY ' + json.dumps({k: v for k, v in result.items() if k != 'measurements'}), flush=True)


if __name__ == '__main__':
    main()
