"""Set matching, valid-target losses, and isolated denoising queries."""

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from .geometry import cxcywh_to_xyxy, generalized_box_iou
from .geometry import box_iou


@torch.no_grad()
def match(outputs, targets):
    maximum = max(len(target["boxes"]) for target in targets)
    if maximum > outputs["boxes"].shape[1]:
        raise ValueError("GT count exceeds query capacity")
    if maximum == 0:
        empty = torch.empty(0,dtype=torch.long,device=outputs["boxes"].device)
        return [(empty,empty) for _ in targets]
    boxes = torch.stack([F.pad(target["boxes"],(0,0,0,maximum-len(target["boxes"]))) for target in targets]).float()
    cost = -outputs["logits"].float().softmax(-1)[...,1:2]
    cost = cost + 5 * torch.cdist(outputs["boxes"].float(),boxes,p=1)
    cost = cost + 2 * (1-generalized_box_iou(cxcywh_to_xyxy(outputs["boxes"].float()),cxcywh_to_xyxy(boxes)))
    if "quads" in outputs:
        quads = torch.stack([F.pad(target["quads"].flatten(1),(0,0,0,maximum-len(target["boxes"]))) for target in targets]).float()
        valid = torch.stack([F.pad(target["quad_valid"],(0,maximum-len(target["boxes"]))) for target in targets])
        cost = cost + 2 * torch.cdist(outputs["quads"].flatten(2).float(),quads,p=1)/8 * valid[:,None]
    cpu_cost = cost.cpu().numpy()
    if not np.isfinite(cpu_cost).all():
        raise ValueError("Non-finite Hungarian cost")
    assignments = []
    for b, target in enumerate(targets):
        count = len(target["boxes"])
        if not count:
            empty = torch.empty(0, dtype=torch.long, device=outputs["boxes"].device)
            assignments.append((empty, empty))
            continue
        rows, cols = linear_sum_assignment(cpu_cost[b,:,:count])
        assignments.append((torch.as_tensor(rows, device=cost.device), torch.as_tensor(cols, device=cost.device)))
    return assignments


def detection_losses(outputs, targets, assignments):
    logits = outputs["logits"].float()
    class_targets = torch.zeros(logits.shape[:2], dtype=torch.long, device=logits.device)
    contributing = torch.zeros_like(class_targets, dtype=torch.bool)
    predictions, expected, quad_pred, quad_gt, type_pred, type_gt = [], [], [], [], [], []
    for b, ((src, dst), target) in enumerate(zip(assignments, targets)):
        if target.get("background_supervision", False):
            contributing[b] = True
        elif target.get("duplicate_background", False) and len(target["boxes"]):
            # Missing objects in real scenes are unknown, not negatives. Only
            # unmatched duplicate predictions on annotated objects get background.
            with torch.no_grad():
                overlaps = box_iou(cxcywh_to_xyxy(outputs["boxes"][b].float()), cxcywh_to_xyxy(target["boxes"].float()))[0]
                contributing[b] = overlaps.amax(1) >= 0.5
        extent=target.get("valid_extent")
        if extent is not None:
            # Padding is known background regardless of missing real-scene labels.
            outside=(outputs["boxes"][b,:,:2].detach()>=extent[None]).any(-1)
            contributing[b] |= outside
        ignored = target.get("ignore_boxes")
        if ignored is not None and len(ignored):
            with torch.no_grad():
                predicted = cxcywh_to_xyxy(outputs["boxes"][b].float())
                intersection = (torch.minimum(predicted[:,None,2:],ignored[None,:,2:])-torch.maximum(predicted[:,None,:2],ignored[None,:,:2])).clamp(min=0).prod(-1)
                area = (predicted[:,2:]-predicted[:,:2]).clamp(min=0).prod(-1)
                contributing[b] &= (intersection/area[:,None].clamp(min=1e-8)).amax(1) < 0.5
        contributing[b, src] = True
        class_targets[b, src] = 1
        if not len(src):
            continue
        predictions.append(outputs["boxes"][b, src].float())
        expected.append(target["boxes"][dst].float())
        if "quads" in outputs:
            valid = target["quad_valid"][dst]
            quad_pred.append(outputs["quads"][b, src][valid].float())
            quad_gt.append(target["quads"][dst][valid].float())
        if "types" in outputs:
            valid = target["types"][dst] >= 0
            type_pred.append(outputs["types"][b, src][valid].float())
            type_gt.append(target["types"][dst][valid])
    if contributing.any():
        classification = F.cross_entropy(logits[contributing], class_targets[contributing], weight=logits.new_tensor([0.1, 1.0]))
    else:
        classification = logits.sum() * 0
    zero = logits.sum() * 0
    losses = {"class": classification, "box": zero, "giou": zero, "corner": zero, "type": zero}
    if predictions:
        p, g = torch.cat(predictions), torch.cat(expected)
        losses["box"] = F.l1_loss(p, g, reduction="sum") / len(p)
        losses["giou"] = (1 - generalized_box_iou(cxcywh_to_xyxy(p), cxcywh_to_xyxy(g)).diag()).mean()
    if quad_pred and sum(len(x) for x in quad_pred):
        losses["corner"] = F.l1_loss(torch.cat(quad_pred), torch.cat(quad_gt))
    if type_pred and sum(len(x) for x in type_pred):
        losses["type"] = F.cross_entropy(torch.cat(type_pred), torch.cat(type_gt))
    return losses


def detection_total(losses):
    return losses["class"] + 5 * losses["box"] + 2 * losses["giou"] + 2 * losses["corner"] + 0.2 * losses["type"]


def make_denoising(targets, num_queries, groups=2, noise_scale=0.4):
    maximum = max(len(t["boxes"]) for t in targets)
    if maximum == 0:
        return None
    device = targets[0]["boxes"].device
    length = maximum * 2 * groups
    boxes = torch.zeros(len(targets), length, 4, device=device) + 0.5
    expected = torch.zeros_like(boxes)
    classes = torch.zeros(len(targets), length, dtype=torch.long, device=device)
    valid = torch.zeros_like(classes, dtype=torch.bool)
    positive = torch.zeros_like(valid)
    for b, target in enumerate(targets):
        count = len(target["boxes"])
        gt = target["boxes"]
        for group in range(groups):
            for negative in [False, True]:
                start = group * maximum * 2 + int(negative) * maximum
                expected[b, start:start+count] = gt
                sign = torch.where(torch.rand_like(gt) > 0.5, 1.0, -1.0)
                magnitude = torch.rand_like(gt) + (1.0 if negative else 0.0)
                noise = sign * magnitude
                scale = torch.cat((gt[:, 2:], gt[:, 2:]), 1)
                boxes[b, start:start+count] = (gt + noise * scale * noise_scale * 0.5).clamp(1e-4, 1-1e-4)
                valid[b, start:start+count] = True
                positive[b, start:start+count] = not negative
                classes[b, start:start+count] = int(not negative)
    mask = torch.zeros(num_queries + length, num_queries + length, device=device, dtype=torch.bool)
    mask[:num_queries, num_queries:] = True
    for group in range(groups):
        a, z = num_queries + group * maximum * 2, num_queries + (group + 1) * maximum * 2
        mask[a:z, num_queries:] = True
        mask[a:z, a:z] = False
    # Input labels do not reveal positive/background targets.
    labels = torch.ones_like(classes)
    labels[torch.rand_like(boxes[..., 0]) < 0.2] = 0
    return {"boxes": boxes, "labels": labels, "expected": expected, "classes": classes,
            "valid": valid, "positive": positive, "attention_mask": mask}


class SetCriterion(nn.Module):
    def forward(self, outputs, targets, dn=None):
        assignments = match(outputs, targets)
        losses = detection_losses(outputs, targets, assignments)
        total = detection_total(losses)
        auxiliary = total * 0
        for output in outputs["aux"]:
            auxiliary = auxiliary + detection_total(detection_losses(output, targets, match(output, targets)))
        if outputs["aux"]:
            auxiliary = auxiliary / len(outputs["aux"])
        losses["aux"] = auxiliary
        total = total + 0.5 * auxiliary
        dn_loss = total * 0
        if dn is not None:
            pred = outputs["dn"]
            dn_loss = F.cross_entropy(pred["logits"][dn["valid"]].float(), dn["classes"][dn["valid"]])
            positive = dn["positive"]
            if positive.any():
                p, g = pred["boxes"][positive].float(), dn["expected"][positive]
                dn_loss = dn_loss + 5 * F.l1_loss(p, g, reduction="sum") / len(p)
                dn_loss = dn_loss + 2 * (1 - generalized_box_iou(cxcywh_to_xyxy(p), cxcywh_to_xyxy(g)).diag()).mean()
        losses["dn"] = dn_loss
        return total + dn_loss, losses, assignments


def weighted_text_loss(logits, tokens, tokenizer, settings=None):
    settings = settings or {}
    target = tokens[:, 1:]
    losses = F.cross_entropy(logits.float().transpose(1, 2), target,
                             ignore_index=tokenizer.PAD, reduction='none')
    weights = (target != tokenizer.PAD).float()
    if not settings:
        return (losses.sum(1)/weights.sum(1).clamp(min=1)).mean()
    province_ids = [i for c,i in tokenizer.mapping.items() if len(c)==1 and '\u4e00' <= c <= '\u9fff']
    province = torch.isin(target[:,0],torch.tensor(province_ids,device=target.device))
    weights[:,0] *= torch.where(province, weights.new_tensor(settings.get('province_weight',1.)), weights.new_tensor(1.))
    one, seven = tokenizer.mapping.get('1'), tokenizer.mapping.get('7')
    if one is not None and seven is not None:
        digit = (target==one)|(target==seven)
        weights *= torch.where(digit, weights.new_tensor(settings.get('digit_17_weight',1.)), weights.new_tensor(1.))
    result = ((losses*weights).sum(1)/weights.sum(1).clamp(min=1)).mean()
    if one is not None and seven is not None and settings.get('digit_17_margin_weight',0):
        signed_gap = (logits[...,one].float()-logits[...,seven].float())*torch.where(target==one,1.,-1.)
        auxiliary = F.softplus(1.-signed_gap)*digit
        result = result + settings['digit_17_margin_weight']*(auxiliary.sum(1)/digit.sum(1).clamp(min=1)).mean()
    return result


def recognition_loss(model, outputs, targets, assignments, tokenizer, gt_probability=0.0, jitter=0.0, text_settings=None):
    batch_ids, quads, instances, texts = [], [], [], []
    for b, ((src, dst), target) in enumerate(zip(assignments, targets)):
        valid = target["text_valid"][dst]
        src, dst = src[valid], dst[valid]
        if not len(src):
            continue
        use_gt = torch.rand((), device=src.device).item() < gt_probability
        quad = target["quads"][dst] if use_gt else outputs["quads"][b, src].detach()
        if use_gt and jitter:
            size = target["boxes"][dst, 2:]
            shift = (torch.rand(len(src), 1, 2, device=src.device) * 2 - 1) * size[:, None] * jitter
            quad = quad + shift
        batch_ids.append(torch.full_like(src, b))
        quads.append(quad)
        instances.append(outputs["instances"][b, src])
        texts.extend(target["texts"][int(i)] for i in dst)
    if not texts:
        return outputs["logits"].sum() * 0, 0
    memory, valid, province = model.regions(outputs, torch.cat(batch_ids), torch.cat(quads), torch.cat(instances),return_province=True)
    tokens = tokenizer.encode(texts, memory.device)
    logits = model.text(tokens[:, :-1], memory, valid,province_bias=model.province_bias(province))
    loss = weighted_text_loss(logits, tokens, tokenizer, text_settings)
    if province is not None:
        target = torch.full((len(texts),),-100,device=province.device,dtype=torch.long)
        for index,token in enumerate(model.text.province_token_ids):
            target[tokens[:,1]==token] = index
        auxiliary = F.cross_entropy(province.float(),target,ignore_index=-100) if (target!=-100).any() else province.sum()*0
        outputs['province_aux_loss'] = auxiliary
        outputs['province_aux_accuracy'] = ((province.argmax(-1)==target)[target!=-100].float().mean()
                                          if (target!=-100).any() else province.new_zeros(()))
        loss = loss+(text_settings or {}).get('province_aux_weight',.3)*auxiliary
    return loss, len(texts)
