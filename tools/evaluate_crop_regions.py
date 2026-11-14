"""Diagnose provided-crop OCR at training-like scale; never full-scene E2E."""

import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lpr.inference import beam_decode
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer
from tools.evaluate_external import crop_metrics


class CropCanvas(Dataset):
    def __init__(self, manifest):
        self.records = [json.loads(line) for line in manifest.read_text().splitlines()]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = cv2.cvtColor(cv2.imread(record['image_path']), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        scale = min(192 / w, 96 / h)
        nw, nh = round(w * scale), round(h * scale)
        x, y = (896 - nw) // 2, (512 - nh) // 2
        canvas = np.zeros((512, 896, 3), np.float32)
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        canvas[y:y+nh, x:x+nw] = (image.astype(np.float32) / 255 - [.485, .456, .406]) / [.229, .224, .225]
        quad = torch.tensor([[x/896, y/512], [(x+nw)/896, y/512],
                             [(x+nw)/896, (y+nh)/512], [x/896, (y+nh)/512]])
        return torch.from_numpy(canvas).permute(2, 0, 1), quad, index


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    output = Path('runs/external_eval_step15000')
    manifest = Path('data/manifests/external_evaluation/crop_2025_all.jsonl')
    state = torch.load('checkpoints/base_step_015000.pt', map_location='cpu', weights_only=False)
    tokenizer = Tokenizer(**state['vocabulary'])
    model = PlateModel(len(tokenizer), pretrained=False, **state['model_config']).cuda().eval()
    model.load_state_dict(state['model']); step = state['step']; del state
    dataset = CropCanvas(manifest)
    loader = DataLoader(dataset, batch_size=8, num_workers=2, pin_memory=True)
    records = []; start = time.perf_counter(); last = 0
    for images, quads, indices in loader:
        images, quads = images.cuda(), quads.cuda()
        mask = torch.ones((len(images), 512, 896), dtype=torch.bool, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs = model(images, mask)
            batch = torch.arange(len(images), device='cuda')
            memory, valid = model.regions(outputs, batch, quads, torch.zeros_like(outputs['instances'][:, 0]))
            texts, confidences, _ = beam_decode(model.text, memory, tokenizer, valid, width=3)
        for index, text, confidence in zip(indices.tolist(), texts, confidences.tolist()):
            source = dataset.records[index]
            records.append({'image_id': source['image_id'],
                            'gt': [{'text': source['objects'][0]['text']}],
                            'pred': [{'text': text, 'score': 1., 'text_confidence': confidence}]})
        if len(records) - last >= 500 or len(records) == len(dataset):
            print(f'Provided-region diagnostic {len(records)}/{len(dataset)}', flush=True)
            last = len(records)
    result = crop_metrics(records, .5)
    result.update(step=step, evaluation_scope='Post-hoc provided-region OCR diagnostic, not full-scene E2E or the original frozen protocol.',
                  protocol='Preserve aspect ratio; fit crop within 192x96, center on mean-color 512x896 canvas; canvas fully valid; input crop extent; zero instance condition; beam3; no confidence rejection.',
                  selection='Protocol chosen after observing the original pipeline failure and an eight-image smoke, so this is exploratory, not an untouched benchmark.',
                  images_filtered=0, weights_updated=False, elapsed_seconds_with_concurrent_training=time.perf_counter()-start)
    (output / 'crop_provided_region_diagnostic.predictions.json').write_text(json.dumps(records, ensure_ascii=True))
    (output / 'crop_provided_region_diagnostic.json').write_text(json.dumps(result, ensure_ascii=True, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
