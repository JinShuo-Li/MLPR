"""Full-image evaluation with predicted geometry and explicit duplicate penalties."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.optimize import linear_sum_assignment

from .data import PlateDataset, collate, move_targets
from .geometry import box_iou, cxcywh_to_xyxy
from .model import PlateModel
from .tokenizer import Tokenizer


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


@torch.inference_mode()
def collect_predictions(model, loader, tokenizer, device="cuda", decode_threshold=0.05, gt_ocr=False, protocol=None):
    model.eval()
    records = []
    for images, masks, targets in loader:
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        targets = move_targets(targets, device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            outputs = model(images, masks)
            if model.native_roi:
                from .native_roi import attach_native_context
                attach_native_context(outputs,targets,images.shape[-2:],allow_file_fallback=True)
            scores = outputs["logits"].float().softmax(-1)[..., 1]
            batch_ids, query_ids = (scores >= decode_threshold).nonzero(as_tuple=True)
            texts, confidences, truncated = [], [], []
            if len(batch_ids):
                if protocol is not None:
                    from .inference import decode_regions
                    texts, confidences, truncated = decode_regions(model, outputs, batch_ids, query_ids, tokenizer, protocol)
                # Limit the regional batch to bound evaluation memory in early
                # training when many unmatched queries have high foreground scores.
                for start in range(0, len(batch_ids) if protocol is None else 0, 64):
                    bi, qi = batch_ids[start:start+64], query_ids[start:start+64]
                    memory, valid, province = model.regions(outputs, bi, outputs["quads"][bi, qi], outputs["instances"][bi, qi],return_province=True)
                    tt, cc, hit = model.text.generate(memory, tokenizer, valid,province_bias=model.province_bias(province))
                    texts.extend(tt); confidences.extend(cc.float().tolist()); truncated.extend(hit.tolist())
            lookup = {(int(b), int(q)): (text, conf, hit) for b, q, text, conf, hit in zip(batch_ids, query_ids, texts, confidences, truncated)}
            gt_texts = {}
            if gt_ocr:
                # This is an explicitly separate diagnostic, never the E2E result.
                # A zero instance condition makes it independent of GT/query matching.
                for b, target in enumerate(targets):
                    ids = target["text_valid"].nonzero().flatten()
                    if len(ids):
                        memory, valid = model.regions(outputs, torch.full_like(ids, b), target["quads"][ids], images.new_zeros(len(ids), model.dim))
                        decoded, _, _ = model.text.generate(memory, tokenizer, valid)
                        gt_texts[b] = dict(zip(ids.tolist(), decoded))
        for b, target in enumerate(targets):
            preds = []
            for q in range(model.num_queries):
                text, conf, hit = lookup.get((b, q), ("", 0.0, False))
                preds.append({"score": float(scores[b, q]), "box": outputs["boxes"][b, q].float().cpu().tolist(),
                              "quad": outputs["quads"][b, q].float().cpu().tolist(), "text": text,
                              "text_confidence": conf, "length_limit_hit": hit, "query": q})
            gt = [{"box": box.tolist(), "text": target["texts"][j], "readable": bool(target["text_valid"][j])} for j, box in enumerate(target["boxes"].cpu())]
            records.append({"image_id": target["image_id"], "image_path": target["image_path"], "gt": gt, "pred": preds, "gt_region_text": gt_texts.get(b, {})})
            if protocol is not None:
                for pred in preds:
                    pred['detection_score'] = pred['score']
                    pred['score'] *= pred['text_confidence'] ** protocol.get('text_score_weight', 0.)
    return records


def average_precision(records, iou_threshold=0.5):
    entries, total = [], 0
    for record in records:
        targets = torch.tensor([x["box"] for x in record["gt"]]).reshape(-1, 4)
        total += len(targets)
        predictions = sorted(record["pred"], key=lambda x: x["score"], reverse=True)
        boxes = torch.tensor([x["box"] for x in predictions]).reshape(-1, 4)
        iou = box_iou(cxcywh_to_xyxy(boxes), cxcywh_to_xyxy(targets))[0].numpy()
        used = set()
        for i, pred in enumerate(predictions):
            candidates = [j for j in range(len(targets)) if j not in used and iou[i, j] >= iou_threshold]
            correct = bool(candidates)
            if correct:
                used.add(max(candidates, key=lambda j: iou[i, j]))
            entries.append((pred["score"], correct))
    if not total or not entries:
        return 0.0
    entries.sort(key=lambda x: x[0], reverse=True)
    tp = np.cumsum([x[1] for x in entries])
    recall, precision = tp / total, tp / np.arange(1, len(entries) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.mean([envelope[recall >= threshold].max() if (recall >= threshold).any() else 0.0 for threshold in np.linspace(0, 1, 101)]))


def metrics(records, threshold=0.5, include_ap=True):
    count = defaultdict(float)
    usage = [0] * 16
    strata = defaultdict(lambda: [0, 0, 0])
    for record in records:
        gt = record["gt"]
        pred = [p for p in record["pred"] if p["score"] >= threshold]
        gb = torch.tensor([g["box"] for g in gt]).reshape(-1, 4)
        pb = torch.tensor([p["box"] for p in pred]).reshape(-1, 4)
        iou = box_iou(cxcywh_to_xyxy(pb), cxcywh_to_xyxy(gb))[0].numpy()
        pairs = []
        if len(pred) and len(gt):
            # Maximize eligible-pair cardinality before IoU.
            rows, cols = linear_sum_assignment(-((iou >= 0.5) * 100 + iou))
            pairs = [(i, j) for i, j in zip(rows, cols) if iou[i, j] >= 0.5]
        matched = len(pairs)
        count["tp"] += matched; count["predictions"] += len(pred); count["gt"] += len(gt)
        count["count_absolute_error"] += abs(len(pred) - len(gt))
        exact = 0
        unreadable_matches = 0
        for i, j in pairs:
            usage[pred[i]["query"]] += 1
            if gt[j]["readable"]:
                count["readable_localized"] += 1
                success = pred[i]["text"] == gt[j]["text"]
                exact += success
                count["character_errors_localized"] += edit_distance(pred[i]["text"], gt[j]["text"])
                count["characters_localized"] += len(gt[j]["text"])
            else:
                unreadable_matches += 1
        readable = sum(g["readable"] for g in gt)
        count["e2e_tp"] += exact
        count["readable_gt"] += readable
        count["e2e_predictions"] += len(pred) - unreadable_matches
        count["unreadable_gt"] += len(gt) - readable
        count["unreadable_tp"] += unreadable_matches
        count["scene_success"] += exact == readable and matched == len(gt) and len(pred) == len(gt)
        if len(gt) and len(pred):
            count["duplicate_predictions"] += sum(max(0, int((iou[:, j] >= 0.5).sum()) - 1) for j in range(len(gt)))
        bucket = "0" if not len(gt) else "1" if len(gt) == 1 else "2" if len(gt) == 2 else "3-4" if len(gt) <= 4 else "5+"
        strata[bucket][0] += matched; strata[bucket][1] += len(gt); strata[bucket][2] += len(pred)
        for j, text in record.get("gt_region_text", {}).items():
            count["gt_region_ocr_total"] += 1
            count["gt_region_ocr_correct"] += text == gt[int(j)]["text"]
    precision = count["tp"] / max(count["predictions"], 1)
    recall = count["tp"] / max(count["gt"], 1)
    ep = count["e2e_tp"] / max(count["e2e_predictions"], 1)
    er = count["e2e_tp"] / max(count["readable_gt"], 1)
    result = {"images": len(records), "confidence_threshold": threshold, "gt_plates": int(count["gt"]),
              "readable_gt_plates": int(count["readable_gt"]), "predicted_plates": int(count["predictions"]),
              "detection_precision": precision, "detection_recall": recall, "detection_f1": 2 * precision * recall / max(precision + recall, 1e-8),
              "e2e_precision": ep, "e2e_recall": er, "e2e_f1": 2 * ep * er / max(ep + er, 1e-8),
              "localized_readable_plates": int(count["readable_localized"]),
              "localized_ocr_exact_accuracy": count["e2e_tp"] / count["readable_localized"] if count["readable_localized"] else None,
              "localized_ocr_cer": count["character_errors_localized"] / count["characters_localized"] if count["characters_localized"] else None,
              "mean_count_error": count["count_absolute_error"] / max(len(records), 1),
              "full_scene_success_rate": count["scene_success"] / max(len(records), 1),
              "duplicate_predictions": int(count["duplicate_predictions"]), "matched_query_usage": usage,
              "by_plate_count": {k: {"recall": v[0] / max(v[1], 1), "precision": v[0] / max(v[2], 1), "gt_plates": v[1]} for k, v in strata.items()}}
    if count["unreadable_gt"]:
        result["unreadable_detection_recall"] = count["unreadable_tp"] / count["unreadable_gt"]
    if count["gt_region_ocr_total"]:
        result["gt_region_zero_condition_ocr_accuracy"] = count["gt_region_ocr_correct"] / count["gt_region_ocr_total"]
    if include_ap:
        aps = [average_precision(records, float(t)) for t in np.arange(0.5, 1, 0.05)]
        result["ap50"], result["ap50_95"] = aps[0], float(np.mean(aps))
    return result


def calibrate_threshold(records, thresholds=None, minimum_recall=0.):
    candidates = [metrics(records, float(t), include_ap=False) for t in
                  (np.arange(0.1, 0.91, 0.05) if thresholds is None else thresholds)]
    # If OCR is not yet learned, detection F1 remains a useful secondary criterion.
    eligible = [v for v in candidates if v['detection_recall'] >= minimum_recall]
    best = max(eligible, key=lambda x: (x["e2e_f1"], x["detection_f1"])) if eligible else max(
        candidates, key=lambda x: (x['detection_recall'], x['e2e_f1']))
    return best["confidence_threshold"], candidates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--calibrate", action="store_true", help="Use only with validation data")
    p.add_argument("--gt-ocr", action="store_true")
    p.add_argument("--protocol", help="Explicit JSON inference protocol; omitted preserves the baseline")
    args = p.parse_args()
    torch.set_num_threads(8)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tokenizer = Tokenizer(**checkpoint["vocabulary"])
    model = PlateModel(len(tokenizer), pretrained=False, **checkpoint["model_config"]).cuda()
    model.load_state_dict(checkpoint["model"])
    protocol = json.loads(Path(args.protocol).read_text()) if args.protocol else None
    if protocol:
        from .inference import collect_protocol_predictions
        records = collect_protocol_predictions(model, args.manifest, tokenizer, protocol, gt_ocr=args.gt_ocr)
    else:
        dataset = PlateDataset(args.manifest, image_size=tuple(checkpoint['image_size']))
        loader = DataLoader(dataset, batch_size=8, num_workers=4, pin_memory=True, collate_fn=collate)
        records = collect_predictions(model, loader, tokenizer, gt_ocr=args.gt_ocr)
    threshold = args.threshold if args.threshold is not None else (protocol.get('threshold', .5) if protocol else checkpoint.get("threshold", 0.5))
    sweep = None
    if args.calibrate:
        threshold, sweep = calibrate_threshold(records, protocol.get('threshold_candidates') if protocol else None,
                                               protocol.get('minimum_detection_recall', 0.) if protocol else 0.)
    result = metrics(records, threshold)
    result.update({"step": checkpoint["step"], "protocol": "Official source annotations; predicted regions; no NMS; coverage not certified exhaustive."})
    if protocol:
        result['inference_protocol'] = protocol
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    output.with_suffix(".predictions.json").write_text(json.dumps(records, ensure_ascii=True))
    if sweep is not None:
        output.with_suffix(".thresholds.json").write_text(json.dumps(sweep, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
