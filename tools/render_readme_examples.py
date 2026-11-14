"""Plot three verified successful multi-plate predictions for the project README."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle, Polygon
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from lpr.geometry import box_iou, cxcywh_to_xyxy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, default=Path(
        'runs/mixed_pilot/validation_multiscale_fixed_step_007000.predictions.json'))
    parser.add_argument('--output', type=Path, default=Path('docs/assets/showcase'))
    parser.add_argument('--step', type=int, default=7000)
    args = parser.parse_args()
    records = json.loads(args.predictions.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    font = FontProperties(fname='data/audits/NotoSansCJKsc-Regular.otf')
    colors = ['#2dd4bf', '#fbbf24', '#c084fc']
    exported = []
    for number, index in enumerate([1, 3, 63], 1):
        record = records[index]
        predictions = sorted([p for p in record['pred'] if p['score'] >= .5], key=lambda p: p['box'][1])
        gt = record['gt']
        assert len(gt) == len(predictions) == 3 and all(g['readable'] for g in gt)
        iou = box_iou(cxcywh_to_xyxy(torch.tensor([p['box'] for p in predictions])),
                      cxcywh_to_xyxy(torch.tensor([g['box'] for g in gt])))[0].numpy()
        rows, cols = linear_sum_assignment(-((iou >= .5) * 100 + iou))
        assert all(iou[i, j] >= .5 and predictions[i]['text'] == gt[j]['text'] for i, j in zip(rows, cols))
        image = cv2.cvtColor(cv2.imread(record['image_path']), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        scale = min(512 / h, 896 / w)
        factors = np.array([896 * w / round(w * scale), 512 * h / round(h * scale)])
        fig = plt.figure(figsize=(12, 9.6), facecolor='#101827')
        fig.text(.035, .966, f'MULTI-PLATE RECOGNITION  /  CASE {number:02d}', color='white', fontsize=16, weight='bold')
        fig.text(.035, .935, f'3 / 3 plates localized and read exactly    |    Step {args.step:,}    |    Predicted regions only',
                 color='#b5c6d9', fontsize=10)
        ax = fig.add_axes([.025, .255, .95, .655])
        ax.imshow(image); ax.axis('off')
        entries = []
        for i, pred in enumerate(predictions):
            color = colors[i]
            cx, cy, bw, bh = np.array(pred['box']) * np.tile(factors, 2)
            x, y = cx - bw / 2, cy - bh / 2
            quad = np.array(pred['quad']) * factors
            ax.add_patch(Rectangle((x, y), bw, bh, linewidth=2.1, edgecolor=color, facecolor='none'))
            ax.add_patch(Polygon(quad, closed=True, linewidth=1.2, linestyle='--', edgecolor='white', facecolor='none'))
            ax.annotate(f'P{i + 1}  {pred["score"]:.3f}', (x, y), xytext=(0, -5), textcoords='offset points',
                        color='#101827', fontsize=8, weight='bold',
                        bbox=dict(boxstyle='round,pad=.25', facecolor=color, edgecolor='none'))
            crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad.astype(np.float32),
                                       np.float32([[0, 0], [311, 0], [311, 79], [0, 79]])), (312, 80))
            left = .04 + i * .323
            crop_ax = fig.add_axes([left, .11, .277, .09])
            crop_ax.imshow(crop); crop_ax.axis('off')
            fig.text(left, .216, f'P{i + 1}  /  EXACT MATCH', color=color, fontsize=10, weight='bold')
            fig.text(left, .073, pred['text'], color='white', fontsize=16, fontproperties=font)
            fig.text(left, .043, f'Det {pred["detection_score"]:.3f}   OCR {pred["text_confidence"]:.3f}   Score {pred["score"]:.3f}',
                     color='#b5c6d9', fontsize=8)
            entries.append({'label': f'P{i + 1}', 'text': pred['text'], 'bbox_xyxy': [x, y, x + bw, y + bh],
                            'quad': quad.tolist(), 'detection_score': pred['detection_score'],
                            'text_confidence': pred['text_confidence'], 'score': pred['score'],
                            'matched_gt_iou': float(iou[i, cols[list(rows).index(i)]]), 'exact_match': True})
        filename = f'multi_plate_{number:02d}.jpg'
        fig.savefig(args.output / filename, dpi=140, facecolor=fig.get_facecolor(), pil_kwargs={'quality': 90})
        plt.close(fig)
        exported.append({'case': number, 'asset': filename, 'source': 'CRPD-multi',
                         'project_split': 'validation', 'step': args.step, 'accepted_predictions': 3,
                         'ground_truth_plates': 3, 'full_scene_success': True,
                         'source_image_sha256': hashlib.sha256(Path(record['image_path']).read_bytes()).hexdigest(),
                         'predictions': entries})
    (args.output / 'predictions.json').write_text(json.dumps(exported, ensure_ascii=True, indent=2) + '\n')
    print(f'Rendered {len(exported)} verified examples, with {sum(len(e["predictions"]) for e in exported)} predicted plates.')


if __name__ == '__main__':
    main()
