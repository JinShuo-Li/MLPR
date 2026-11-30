"""Memory-bounded beam decoding and predicted-region crop alternatives."""

import torch
import copy


@torch.no_grad()
def beam_decode(decoder, memory, tokenizer, valid=None, width=3, length_penalty=0.6, province_bias=None):
    if width == 1:
        return decoder.generate(memory, tokenizer, valid,**({'province_bias':province_bias} if province_bias is not None else {}))
    batch = len(memory)
    tokens = torch.full((batch, 1, 1), tokenizer.BOS, dtype=torch.long, device=memory.device)
    scores = memory.new_zeros(batch, 1, dtype=torch.float32)
    lengths = torch.zeros_like(scores)
    done = torch.zeros_like(scores, dtype=torch.bool)
    for _ in range(decoder.max_length + 1):
        beams = tokens.shape[1]
        expanded = memory[:, None].expand(-1, beams, -1, -1).flatten(0, 1)
        mask = None if valid is None else valid[:, None].expand(-1, beams, -1).flatten(0, 1)
        kwargs = {} if province_bias is None else {'province_bias':province_bias[:,None].expand(-1,beams,-1).flatten(0,1)}
        logits = decoder(tokens.flatten(0, 1), expanded, mask,**kwargs)[:, -1].float()
        logits[:, [tokenizer.PAD, tokenizer.BOS, tokenizer.UNK]] = -float('inf')
        logp = logits.log_softmax(-1).reshape(batch, beams, -1)
        logp = logp.masked_fill(done[..., None], -float('inf'))
        logp[..., tokenizer.EOS] = torch.where(done, 0., logp[..., tokenizer.EOS])
        candidates = scores[..., None] + logp
        next_lengths = lengths + (~done)
        ranks = candidates / next_lengths.clamp(min=1)[..., None].pow(length_penalty)
        _, indices = ranks.flatten(1).topk(width, dim=1)
        parent, token = indices // logits.shape[-1], indices % logits.shape[-1]
        tokens = torch.cat((tokens.gather(1, parent[..., None].expand(-1, -1, tokens.shape[-1])), token[..., None]), -1)
        scores = candidates.flatten(1).gather(1, indices)
        lengths = next_lengths.gather(1, parent)
        done = done.gather(1, parent) | (token == tokenizer.EOS)
        if done.all():
            break
    best = (scores / lengths.clamp(min=1).pow(length_penalty)).argmax(1)
    rows = torch.arange(batch, device=memory.device)
    confidence = (scores[rows, best] / lengths[rows, best].clamp(min=1)).exp()
    return [tokenizer.decode(t[1:decoder.max_length + 1]) for t in tokens[rows, best].tolist()], confidence, ~done[rows, best]


@torch.no_grad()
def decode_regions(model, outputs, batch_ids, query_ids, tokenizer, protocol):
    all_texts, all_confidence, all_truncated = [], [], []
    chunk = protocol.get('region_batch_size', 8)
    margins = protocol.get('crop_margins', [0.])
    for start in range(0, len(batch_ids), chunk):
        bi, qi = batch_ids[start:start + chunk], query_ids[start:start + chunk]
        quad = outputs['quads'][bi, qi]
        alternatives = []
        for margin in margins:
            center = quad.mean(1, keepdim=True)
            expanded = center + (quad - center) * (1 + margin)
            memory, valid, province = model.regions(outputs, bi, expanded, outputs['instances'][bi, qi],return_province=True)
            alternatives.append(beam_decode(model.text, memory, tokenizer, valid,
                                           width=protocol.get('beam_width', 1),province_bias=model.province_bias(province)))
        for i in range(len(bi)):
            selected = max(range(len(alternatives)), key=lambda j: float(alternatives[j][1][i]))
            texts, confidence, truncated = alternatives[selected]
            all_texts.append(texts[i]); all_confidence.append(float(confidence[i]))
            all_truncated.append(bool(truncated[i]))
    return all_texts, all_confidence, all_truncated


def _prediction_box(prediction):
    if 'bbox_xyxy' in prediction:
        return prediction['bbox_xyxy']
    cx, cy, width, height = prediction['box']
    return [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]


def _box_iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def suppress_duplicate_boxes(predictions, iou_threshold=0.5):
    """Greedy duplicate suppression on original-image predicted boxes.

    Keeps the highest-scoring prediction in each overlapping group. Surviving
    predictions retain their original order so output stays deterministic.
    """
    if iou_threshold <= 0:
        return predictions
    boxes = [_prediction_box(prediction) for prediction in predictions]
    order = sorted(range(len(predictions)), key=lambda index: predictions[index]['score'], reverse=True)
    kept = []
    for index in order:
        if all(_box_iou_xyxy(boxes[index], boxes[other]) < iou_threshold for other in kept):
            kept.append(index)
    remaining = set(kept)
    return [prediction for index, prediction in enumerate(predictions) if index in remaining]


def fuse_predictions(first, second, text_score_weight=1.):
    """Associate normalized predicted boxes across two scales without GT matching."""
    from scipy.optimize import linear_sum_assignment
    from .geometry import box_iou, cxcywh_to_xyxy
    assert len(first) == len(second)
    fused = []
    for a, b in zip(first, second):
        assert a['image_id'] == b['image_id']
        pa = [p for p in a['pred'] if p.get('detection_score', p['score']) >= .05]
        pb = [p for p in b['pred'] if p.get('detection_score', p['score']) >= .05]
        pairs = []
        if pa and pb:
            ba = torch.tensor([p['box'] for p in pa]); bb = torch.tensor([p['box'] for p in pb])
            iou = box_iou(cxcywh_to_xyxy(ba), cxcywh_to_xyxy(bb))[0].numpy()
            rows, cols = linear_sum_assignment(-((iou >= .5) * 100 + iou))
            pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if iou[i, j] >= .5]
        used_a, used_b = {i for i, _ in pairs}, {j for _, j in pairs}
        predictions = []
        for i, j in pairs:
            chosen = copy.deepcopy(max([pa[i], pb[j]], key=lambda p: p['text_confidence']))
            chosen['detection_score'] = max(pa[i].get('detection_score', pa[i]['score']),
                                            pb[j].get('detection_score', pb[j]['score']))
            chosen['scale_votes'] = 2
            predictions.append(chosen)
        predictions.extend(copy.deepcopy(p) for i, p in enumerate(pa) if i not in used_a)
        predictions.extend(copy.deepcopy(p) for j, p in enumerate(pb) if j not in used_b)
        for pred in predictions:
            pred['detection_score'] = pred.get('detection_score', pred['score'])
            pred['score'] = pred['detection_score'] * pred['text_confidence'] ** text_score_weight
        fused.append(dict(a, pred=predictions))
    return fused


def collect_protocol_predictions(model, manifest, tokenizer, protocol, gt_ocr=False):
    from torch.utils.data import DataLoader
    from .data import PlateDataset, collate
    from .evaluate import collect_predictions
    scales = protocol.get('scales', [protocol['image_size']])
    collected = []
    for size in scales:
        settings = dict(protocol, image_size=size)
        loader = DataLoader(PlateDataset(manifest, tuple(size),include_native=model.native_roi), batch_size=settings.get('batch_size', 1),
                            num_workers=2, pin_memory=True, collate_fn=collate)
        collected.append(collect_predictions(model, loader, tokenizer, protocol=settings, gt_ocr=gt_ocr))
    result = collected[0]
    for records in collected[1:]:
        result = fuse_predictions(result, records, protocol.get('text_score_weight', 0.))
    dedup_iou = protocol.get('dedup_iou', 0.)
    if dedup_iou:
        result = [dict(record, pred=suppress_duplicate_boxes(record['pred'], dedup_iou))
                  for record in result]
    return result
