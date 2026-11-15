"""Run public pretrained plate systems on the exact frozen ID-1000 membership."""

import argparse
from datetime import datetime, timezone
import importlib
import importlib.metadata
import importlib.machinery
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from lpr.evaluate import metrics
from tools.benchmark_protocol import ground_truth, load_frozen_benchmark, normalize_box, sha256


def load_adapter(name):
    if name == 'hyperlpr3_high':
        import onnxruntime as ort
        original_session = ort.InferenceSession
        def session(path, sess_options=None, *args, **kwargs):
            options = sess_options or ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            return original_session(path, options, *args, **kwargs)
        ort.InferenceSession = session
        import hyperlpr3
        from hyperlpr3.config.settings import _DEFAULT_FOLDER_, onnx_runtime_config
        catcher = hyperlpr3.LicensePlateCatcher(detect_level=hyperlpr3.DETECT_LEVEL_HIGH)
        weights = {k: {'path': str(Path(_DEFAULT_FOLDER_) / v), 'sha256': sha256(Path(_DEFAULT_FOLDER_) / v)}
                   for k, v in onnx_runtime_config.items() if k != 'det_model_path_320x'}
        metadata = {'upstream': 'https://github.com/szad670401/HyperLPR', 'package_version': hyperlpr3.__version__,
                    'weights': weights, 'device': 'CPUExecutionProvider', 'detector_input': [640, 640],
                    'settings': 'Official high detector mode; native postprocessing objectness filter 0.25, NMS IoU 0.5, native recognition length filter >=7; no added output threshold.',
                    'compatibility': ['ONNX Runtime intra-op threads 2 and inter-op threads 1; unchanged graph and preprocessing.']}
        def predict(image):
            return [{'text': text, 'score': float(score), 'xyxy': box} for text, score, _, box in catcher(image)]
        return predict, metadata
    repo = Path('data/baselines') / ('yolov5_plate' if name == 'yolov5_plate' else 'yolov8_plate')
    sys.path.insert(0, str(repo.resolve()))
    # Public upstream checkpoints serialize model classes and require the legacy loader.
    original_load = torch.load
    def legacy_load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return original_load(*args, **kwargs)
    torch.load = legacy_load
    device = torch.device('cuda')
    if name == 'yolov8_plate':
        # Avoid unused Explorer/CLI imports; keep the pinned fork's model submodules.
        package = types.ModuleType('ultralytics')
        package.__path__ = [str(repo.resolve() / 'ultralytics')]
        package.__version__ = '8.1.2'
        package.__spec__ = importlib.machinery.ModuleSpec('ultralytics', loader=None, is_package=True)
        sys.modules['ultralytics'] = package
        api = importlib.import_module('detect_rec_plate')
        api.device = device
        api.opt = SimpleNamespace(img_size=640)
        detector_path = repo / 'weights/yolov8s.pt'
    else:
        api = importlib.import_module('detect_plate')
        detector_path = repo / 'weights/plate_detect.pt'
    rec_path = repo / 'weights/plate_rec_color.pth'
    detector = api.load_model(str(detector_path), device)
    recognizer = api.init_model(device, str(rec_path), is_color=True)
    detector.eval()
    metadata = {'upstream': ('https://github.com/we0091234/Chinese_license_plate_detection_recognition'
                            if name == 'yolov5_plate' else 'https://github.com/we0091234/yolov8-plate'),
                'upstream_commit': subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
                'device': 'cuda:0', 'precision': 'FP32', 'detector_input': 'Official single-scale img_size=640',
                'detector_parameters': sum(p.numel() for p in detector.parameters()),
                'recognizer_parameters': sum(p.numel() for p in recognizer.parameters()),
                'weights': {p.name: {'path': str(p), 'sha256': sha256(p)} for p in [detector_path, rec_path]},
                'settings': 'Official detection confidence 0.3, NMS IoU 0.5, native OCR decoder and crop handling; no added text threshold.',
                'compatibility': ['Legacy full-model checkpoint loader in this worker only.',
                                  'Pinned upstream inference code; package initialization excludes unused Explorer/CLI imports.' if name == 'yolov8_plate' else 'No inference changes.']}
    def predict(image):
        if name == 'yolov5_plate':
            results = api.detect_Recognition_plate(detector, image, device, recognizer, 640, is_color=True)
        else:
            results = api.det_rec_plate(image, image, detector, recognizer)
        return [{'text': p['plate_no'], 'score': float(p['detect_conf']), 'xyxy': p['rect']} for p in results]
    return predict, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True, choices=['hyperlpr3_high', 'yolov5_plate', 'yolov8_plate'])
    parser.add_argument('--benchmark', default='configs/benchmarks/id_test_1000_v1.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Check three fixed inputs; never publish as a full evaluation.')
    args = parser.parse_args()
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.baseline != 'hyperlpr3_high':
        torch.cuda.set_per_process_memory_fraction(.10)
    frozen, rows = load_frozen_benchmark(args.benchmark)
    predict, model = load_adapter(args.baseline)
    if args.smoke:
        with torch.inference_mode():
            for row in rows[:3]:
                output = predict(cv2.imread(row['image_path']))
                print(json.dumps({'baseline': args.baseline, 'detections': len(output)}, ensure_ascii=True), flush=True)
        return
    output = args.output or Path('data/audits') / (
        args.baseline + '_id_test_1000_v1_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True, exist_ok=False)
    configuration = {'baseline': args.baseline, 'benchmark_id': frozen['benchmark_id'],
                     'manifest_sha256': frozen['manifest_sha256'], 'images': len(rows), 'model': model,
                     'threshold_policy': 'Use every output accepted by the official inference pipeline; no benchmark calibration.',
                     'coordinate_policy': 'Original-pixel predictions projected to the same rounded 512x896 canvas as the MLPR reference.',
                     'shared_scorer_threshold': 0.0, 'tensorboard_written': False, 'weights_updated': False,
                     'exception_policy': 'Failed images remain in the denominator as no-output cases, with an explicit exception count.',
                     'pretraining_overlap': 'Unknown for public baseline weights; comparisons are off-the-shelf, not controlled training experiments.',
                     'runtime': {k: importlib.metadata.version(k) for k in ['torch', 'numpy', 'opencv-python-headless']}}
    (output / 'configuration.json').write_text(json.dumps(configuration, indent=2) + '\n')
    records, failures = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            image = cv2.imread(row['image_path'])
            if image is None or image.shape[:2] != (row['height'], row['width']) or sha256(row['image_path']) != row['image_sha256']:
                raise ValueError('Frozen image content changed.')
            try:
                outputs = predict(image)
            except Exception as error:
                failures.append({'image_id': row['image_id'], 'error': repr(error)})
                outputs = []
            predictions = [{'box': normalize_box(p['xyxy'], row['width'], row['height']),
                            'text': p['text'], 'score': p['score'], 'query': 0} for p in outputs]
            records.append({'image_id': row['image_id'], 'image_path': row['image_path'],
                            'gt': ground_truth(row), 'pred': predictions})
            if index % 100 == 0:
                print(json.dumps({'baseline': args.baseline, 'done': index, 'total': len(rows),
                                  'exceptions': len(failures), 'elapsed_seconds': time.perf_counter()-start}), flush=True)
    elapsed = time.perf_counter()-start
    (output / 'predictions.json').write_text(json.dumps(records, ensure_ascii=True))
    (output / 'exceptions.json').write_text(json.dumps(failures, ensure_ascii=True, indent=2) + '\n')
    scored = metrics(records, 0.0, include_ap=False)
    scored.pop('matched_query_usage', None)
    sources = {row['image_id']: row['source'] for row in rows}
    scored['by_source'] = {}
    for source in sorted(set(sources.values())):
        values = metrics([r for r in records if sources[r['image_id']] == source], 0.0, include_ap=False)
        values.pop('matched_query_usage', None)
        scored['by_source'][source] = values
    scored.update(exception_images=len(failures), elapsed_seconds_shared_machine=elapsed)
    result = {'configuration': configuration, 'metrics': scored}
    (output / 'results.json').write_text(json.dumps(result, ensure_ascii=True, indent=2) + '\n')
    (output / 'COMPLETE.json').write_text(json.dumps({'images': len(rows), 'status': 'complete', 'tensorboard_written': False})+'\n')
    print('COMPLETE ' + str(output), flush=True)
    print('SUMMARY ' + json.dumps({k: v for k, v in scored.items() if k != 'by_source'}), flush=True)


if __name__ == '__main__':
    main()
