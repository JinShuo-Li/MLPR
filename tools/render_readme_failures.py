"""Render three verified model failures with prediction/GT error attribution."""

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
    records = json.loads(Path('runs/mixed_pilot/validation_multiscale_fixed_step_007000.predictions.json').read_text())
    output = Path('docs/assets/failures'); output.mkdir(parents=True, exist_ok=True)
    font = FontProperties(fname='data/audits/NotoSansCJKsc-Regular.otf')
    selected = [(0, 'NIGHT SCENE / PROVINCE CHARACTER ERROR'),
                (2, 'MULTI-PLATE SCENE / DUPLICATE QUERY OUTPUT'),
                (47, 'BLURRED PLATE / HIGH-CONFIDENCE OCR ERROR')]
    exported = []
    for number, (index, title) in enumerate(selected, 1):
        record = records[index]
        predictions = sorted([p for p in record['pred'] if p['score'] >= .5], key=lambda p: p['box'][1])
        gt = record['gt']
        iou = box_iou(cxcywh_to_xyxy(torch.tensor([p['box'] for p in predictions])),
                      cxcywh_to_xyxy(torch.tensor([g['box'] for g in gt])))[0].numpy()
        rows, cols = linear_sum_assignment(-((iou >= .5) * 100 + iou))
        matching = {int(i): int(j) for i, j in zip(rows, cols) if iou[i, j] >= .5}
        statuses = []
        for i, pred in enumerate(predictions):
            if i not in matching:
                statuses.append('duplicate' if iou[i].max() >= .5 else 'extra_detection')
            else:
                statuses.append('correct' if pred['text'] == gt[matching[i]]['text'] else 'ocr_error')
        assert any(s != 'correct' for s in statuses)
        assert len(matching) == len(gt), 'Selected cases demonstrate OCR/duplicate errors, not missed detections'
        exact = statuses.count('correct')
        image = cv2.cvtColor(cv2.imread(record['image_path']), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]; scale = min(512 / h, 896 / w)
        factors = np.array([896 * w / round(w * scale), 512 * h / round(h * scale)])
        fig = plt.figure(figsize=(14, 9.5), facecolor='#101827')
        fig.text(.03, .961, f'FAILURE {number:02d}  /  {title}', color='white', fontsize=15, weight='bold')
        fig.text(.03, .925, f'Step 7,000   |   {len(gt)} GT plates   |   {len(predictions)} accepted predictions   |   {exact} exact matched plates',
                 color='#b5c6d9', fontsize=10)
        ax = fig.add_axes([.025, .105, .625, .785]); ax.imshow(image); ax.axis('off')
        entries = []
        row_height = min(.25, .82 / len(predictions))
        for i, (pred, status) in enumerate(zip(predictions, statuses)):
            color = '#2dd4bf' if status == 'correct' else '#fbbf24' if status in ['duplicate', 'extra_detection'] else '#fb7185'
            cx, cy, bw, bh = np.array(pred['box']) * np.tile(factors, 2)
            x, y = cx - bw / 2, cy - bh / 2
            quad = np.array(pred['quad']) * factors
            ax.add_patch(Rectangle((x, y), bw, bh, linewidth=2, edgecolor=color, facecolor='none'))
            ax.add_patch(Polygon(quad, closed=True, linewidth=1, linestyle='--', edgecolor='white', facecolor='none'))
            ax.annotate(f'P{i+1} {status.upper().replace("_", " ")}', (x, y),
                        xytext=(0, -22 if status == 'duplicate' else -5), textcoords='offset points',
                        color='#101827', fontsize=7, weight='bold',
                        bbox=dict(boxstyle='round,pad=.2', facecolor=color, edgecolor='none'))
            top = .875 - i * row_height
            fig.text(.68, top, f'P{i+1}  /  {status.upper().replace("_", " ")}', color=color, fontsize=10, weight='bold')
            crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad.astype(np.float32),
                                       np.float32([[0,0],[311,0],[311,79],[0,79]])), (312,80))
            crop_ax = fig.add_axes([.68, top - .085, .285, .07]); crop_ax.imshow(crop); crop_ax.axis('off')
            fig.text(.68, top - .108, 'Pred: ' + pred['text'], color='white', fontsize=11, fontproperties=font)
            j = matching.get(i)
            target_text = gt[j]['text'] if j is not None else None
            fig.text(.68, top - .132, 'GT: ' + (target_text if target_text else '<no additional plate>'),
                     color='#b5c6d9', fontsize=10, fontproperties=font)
            fig.text(.68, top - .151, f'Det {pred["detection_score"]:.3f}  OCR {pred["text_confidence"]:.3f}  Score {pred["score"]:.3f}',
                     color='#b5c6d9', fontsize=8)
            entries.append({'label': f'P{i+1}', 'status': status, 'text': pred['text'], 'gt_text': target_text,
                            'bbox_xyxy': [x, y, x+bw, y+bh], 'quad': quad.tolist(),
                            'score': pred['score'], 'detection_score': pred['detection_score'],
                            'text_confidence': pred['text_confidence'], 'query': pred['query'],
                            'scale_votes': pred.get('scale_votes', 1), 'matched_gt_index': j,
                            'matched_gt_iou': float(iou[i,j]) if j is not None else None,
                            'maximum_gt_iou': float(iou[i].max())})
        fig.text(.03, .045, 'Solid boxes = predictions   |   Dashed white = predicted quadrilaterals   |   GT text is shown only for error analysis',
                 color='#b5c6d9', fontsize=9)
        asset = f'failed_case_{number:02d}.jpg'
        fig.savefig(output / asset, dpi=130, facecolor=fig.get_facecolor(), pil_kwargs={'quality': 90})
        plt.close(fig)
        exported.append({'case': number, 'asset': asset, 'title': title, 'step': 7000,
                         'protocol_id': 'ensemble_beam3_512_768', 'threshold': .5,
                         'project_split': 'validation', 'source': record['image_id'].split('/')[0],
                         'gt_plates': len(gt), 'accepted_predictions': len(predictions),
                         'localized_gt_plates': len(matching), 'exact_matched_plates': exact,
                         'full_scene_success': False, 'source_image_sha256': hashlib.sha256(Path(record['image_path']).read_bytes()).hexdigest(),
                         'predictions': entries})
    assert [sum(p['status'] != 'correct' for p in e['predictions']) for e in exported] == [1,1,1]
    (output / 'predictions.json').write_text(json.dumps(exported, ensure_ascii=True, indent=2) + '\n')
    print('Rendered three verified failure cases: night OCR, duplicate query, blurred OCR.')


if __name__ == '__main__':
    main()
