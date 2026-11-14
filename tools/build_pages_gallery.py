"""Build a minimal, reproducible gallery from the frozen step-20000 evaluation."""

import hashlib
from html import escape
import json
from pathlib import Path
import random

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from lpr.evaluate import metrics
from lpr.geometry import box_iou, cxcywh_to_xyxy
from tools.evaluate_independent_validation import verify_frozen


ROOT = Path('data/validation/independent_v1')
RUN = Path('runs/independent_validation_v1_step20000')
OUT = Path('site')
SEED, THRESHOLD = 20261114, .8


def analyze(row):
    predictions = [p for p in row['pred'] if p['score'] >= THRESHOLD]
    gt = row['gt']
    overlaps = box_iou(cxcywh_to_xyxy(torch.tensor([p['box'] for p in predictions]).reshape(-1, 4)),
                       cxcywh_to_xyxy(torch.tensor([g['box'] for g in gt]).reshape(-1, 4)))[0].numpy()
    pairs = {}
    if len(predictions) and len(gt):
        ii, jj = linear_sum_assignment(-((overlaps >= .5) * 100 + overlaps))
        pairs = {int(i): int(j) for i, j in zip(ii, jj) if overlaps[i, j] >= .5}
    status = ['extra' if i not in pairs else 'exact' if p['text'] == gt[pairs[i]]['text'] else 'wrong text'
              for i, p in enumerate(predictions)]
    missing = [j for j in range(len(gt)) if j not in pairs.values()]
    return predictions, pairs, status, missing


def main():
    verify_frozen(ROOT)
    configuration = json.loads((RUN / 'configuration.json').read_text())
    assert configuration['checkpoint_step'] == 20000
    assert configuration['freeze_sha256'] == hashlib.sha256((ROOT / 'FROZEN.json').read_bytes()).hexdigest()
    annotations = {r['image_id']: r for r in map(json.loads, (ROOT / 'val_core.jsonl').read_text().splitlines())}
    rows = [r for r in json.loads((RUN / 'val_all.scored_predictions.json').read_text()) if r['image_id'] in annotations]
    successes, failures = [], []
    for row in rows:
        a = annotations[row['image_id']]
        success = metrics([row], THRESHOLD, include_ap=False)['full_scene_success_rate'] == 1
        small = any(np.ptp(np.asarray(o['quad'])[:, 1]) / a['height'] <= .08 for o in a['objects'])
        if success and (len(a['objects']) > 1 or small):
            successes.append(row)
        if not success:
            failures.append(row)
    rng = random.Random(SEED)
    chosen = [('success', row) for row in rng.sample(sorted(successes, key=lambda r: r['image_id']), 10)]
    chosen += [('failure', row) for row in rng.sample(sorted(failures, key=lambda r: r['image_id']), 5)]
    (OUT / 'assets').mkdir(parents=True, exist_ok=True)
    cards, exported, previews = [], [], []
    colors = {'exact': '#087c50', 'wrong text': '#c42832', 'extra': '#ad6500'}
    for number, (kind, row) in enumerate(chosen, 1):
        a = annotations[row['image_id']]
        source = cv2.imread(a['image_path'])
        h, w = source.shape[:2]
        scale = min(512 / h, 896 / w)
        factors = np.array([896 * w / round(w * scale), 512 * h / round(h * scale)])
        pps, pairs, status, missing = analyze(row)
        filename = f'case-{number:02d}.webp'
        resized = cv2.resize(source, (round(w * min(1, 1200 / max(w, h))), round(h * min(1, 1200 / max(w, h)))))
        assert cv2.imwrite(str(OUT / 'assets' / filename), resized, [cv2.IMWRITE_WEBP_QUALITY, 88])
        overlays, table, crops, public_predictions = [], [], [], []
        preview = source.copy()
        for j, obj in enumerate(a['objects']):
            q = np.asarray(obj['quad'])
            lo, hi = q.min(0), q.max(0)
            overlays.append(f'<rect class="gt" x="{lo[0]}" y="{lo[1]}" width="{hi[0]-lo[0]}" height="{hi[1]-lo[1]}"/>')
        for i, (pred, state) in enumerate(zip(pps, status)):
            cx, cy, bw, bh = np.asarray(pred['box']) * np.tile(factors, 2)
            x, y = cx - bw / 2, cy - bh / 2
            color = colors[state]
            overlays.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bw:.2f}" height="{bh:.2f}" stroke="{color}"/>')
            overlays.append(f'<text x="{max(0,x):.2f}" y="{max(14,y-4):.2f}" fill="{color}" font-size="{max(14,max(w,h)*.018):.1f}" stroke="white" stroke-width="3" paint-order="stroke">P{i+1}</text>')
            truth = row['gt'][pairs[i]]['text'] if i in pairs else '\u2014'
            table.append(f'<tr><td>P{i+1}</td><td class="plate">{escape(pred["text"])}</td><td class="plate">{escape(truth)}</td><td>{pred["score"]:.3f}</td><td style="color:{color}">{state}</td></tr>')
            quad = np.asarray(pred['quad'], dtype=np.float32) * factors.astype(np.float32)
            crop = cv2.warpPerspective(source, cv2.getPerspectiveTransform(quad, np.float32([[0,0],[255,0],[255,71],[0,71]])), (256,72))
            crop_name = f'case-{number:02d}-p{i+1}.webp'
            assert cv2.imwrite(str(OUT / 'assets' / crop_name), crop, [cv2.IMWRITE_WEBP_QUALITY, 90])
            crops.append(f'<figure><img loading="lazy" width="256" height="72" src="assets/{crop_name}" alt="P{i+1} predicted-region crop"><figcaption>P{i+1}</figcaption></figure>')
            public_predictions.append({'prediction': i+1, 'text': pred['text'], 'matched_gt_text': truth,
                                       'score': pred['score'], 'status': state, 'box_xyxy': [x,y,x+bw,y+bh],
                                       'quad': quad.tolist(), 'crop_asset': 'assets/' + crop_name})
            cv2.rectangle(preview, (max(0,round(x)),max(0,round(y))), (round(x+bw),round(y+bh)),
                          (40,180,40) if state == 'exact' else (0,0,230), max(1,round(max(w,h)/400)))
        for j in missing:
            table.append(f'<tr><td>\u2014</td><td>\u2014</td><td class="plate">{escape(row["gt"][j]["text"])}</td><td>\u2014</td><td class="bad">missed</td></tr>')
        detail = 'multi-plate' if len(a['objects']) > 1 else 'small plate' if kind == 'success' else ', '.join(sorted(set(s for s in status if s != 'exact') | ({'missed'} if missing else set())))
        case = row['image_id'].split('/')[-1]
        title = f'{number if kind == "success" else number-10:02d} / {case}'
        cards.append((kind, f'''<article><h3>{title}<span>{escape(detail)}</span></h3>
<a class="scene" href="assets/{filename}" aria-label="Open full scene {case}"><svg role="img" aria-label="Predicted boxes for {case}" viewBox="0 0 {w} {h}"><image href="assets/{filename}" width="{w}" height="{h}"/>{''.join(overlays)}</svg></a>
<div class="crops">{''.join(crops)}</div><div class="scroll"><table><thead><tr><th>Box</th><th>Prediction</th><th>GT</th><th>Score</th><th>Result</th></tr></thead><tbody>{''.join(table)}</tbody></table></div></article>'''))
        exported.append({'case': case, 'category': kind, 'challenge': detail, 'scene_asset': 'assets/' + filename,
                         'source_image_sha256': a['image_sha256'], 'ground_truth': a['objects'],
                         'predictions': public_predictions, 'missed_gt_indices': missing})
        thumb_scale = min(330/w,240/h)
        thumb = cv2.resize(preview,(round(w*thumb_scale),round(h*thumb_scale)))
        card = np.full((280,350,3),245,np.uint8)
        card[28:28+thumb.shape[0],(350-thumb.shape[1])//2:(350-thumb.shape[1])//2+thumb.shape[1]] = thumb
        cv2.putText(card,f'{number:02d} {case} {kind}',(8,19),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1)
        previews.append(card)
    sections = ''.join(f'<section id="{kind}"><h2>{title}</h2>{"".join(card for group,card in cards if group==kind)}</section>'
                       for kind,title in [('success','10 challenging successes'),('failure','5 failures')])
    summary = json.loads((RUN / 'metrics.json').read_text())['val_core']['0.8']
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ViT-DETR ALPR · Results</title><meta name="description" content="Ten challenging successes and five failures from frozen independent license-plate validation.">
<style>*{box-sizing:border-box}body{margin:40px auto;padding:0 20px;max-width:820px;color:#202020;background:#fff;font:15px/1.6 system-ui,sans-serif}h1{font-size:28px;letter-spacing:-1px;margin:0}h2{font-size:20px;margin:60px 0 0}h3{font-size:14px;font-weight:500;display:flex;justify-content:space-between;gap:16px}h3 span,p,footer{color:#666}p{max-width:720px}a{color:inherit;text-underline-offset:3px}nav{display:flex;gap:22px;margin:24px 0}article{padding:20px 0 30px;border-bottom:1px solid #e8e8e8}.scene{display:block;background:#f6f6f6}.scene svg{display:block;width:100%;max-height:600px}svg rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke}svg text{font-family:system-ui,sans-serif}.gt{display:none;stroke:#666;stroke-dasharray:5 4}body:has(#gt:checked) .gt{display:block}.crops{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0}.crops figure{margin:0}.crops img{max-width:100%;height:auto;width:192px;display:block}figcaption{font-size:11px;color:#666}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;text-align:left}th{color:#777;font-weight:400}td,th{padding:6px 12px 6px 0;white-space:nowrap}.plate{font-family:ui-monospace,monospace}.bad{color:#c42832}label{font-size:13px}footer{font-size:12px;margin:50px 0 20px}@media(max-width:480px){body{margin:24px auto;padding:0 14px}.crops img{width:150px}h3 span{font-size:12px}h2{margin-top:40px}}</style>
<header><h1>ViT-DETR ALPR</h1><p>34.47M parameters · 16 plate queries · Step 20,000 · Threshold 0.8</p>
<p>Frozen independent core: 173 scenes · <strong>58.62% E2E F1</strong> · 93.79% detection recall.<br>Examples below are sampled by outcome, not an accuracy estimate.</p>
<nav><a href="#success">10 successes</a><a href="#failure">5 failures</a><a href="selection.json">Sampling record</a></nav>
<label><input type="checkbox" id="gt"> Show dashed GT boxes</label>
<p><small>Solid boxes: <span style="color:#087c50">exact</span> / <span style="color:#c42832">wrong text</span> / <span style="color:#ad6500">extra</span>. Crops use predicted quadrilaterals. Score = detection confidence × OCR confidence. Click a scene to enlarge.</small></p></header>'''
    html += sections
    html += '''<footer>Fixed random seed 20261114. Ten successes sampled from 12 eligible scenes with multiple plates or a plate height ≤8% of image height; five failures sampled from 75 failed core scenes. Success requires one-to-one IoU ≥0.5, exact text, and no missing or extra plates. No model updates or annotation changes were made for this gallery.<br>Source: <a href="https://github.com/treeandgrass/License-plate-data-set">LPDS</a>. Images retain source watermarks. Province symbols are annotation data. <a href="https://github.com/JinShuo-Li/vit-detr-alpr">Project repository</a>.</footer></html>'''
    (OUT / 'index.html').write_text(html)
    receipt = {'seed': SEED, 'threshold': THRESHOLD, 'step': 20000, 'eligible_challenging_successes': len(successes),
               'eligible_failures': len(failures), 'selection': 'Sorted case IDs, random.Random(seed), successes then failures; no resampling',
               'checkpoint_sha256': configuration['checkpoint_sha256'], 'freeze_sha256': configuration['freeze_sha256'],
               'core_metrics': summary, 'cases': exported}
    (OUT / 'selection.json').write_text(json.dumps(receipt, ensure_ascii=True, indent=2)+'\n')
    (OUT / '.nojekyll').touch()
    cv2.imwrite('data/audits/independent_validation_v1/pages_preview.jpg', np.concatenate([np.concatenate(previews[i:i+3],axis=1) for i in range(0,15,3)],axis=0))
    print(json.dumps({'successes':len(successes),'failures':len(failures),'exported':len(exported),'cases':[x['case'] for x in exported]}))


if __name__ == '__main__':
    main()
