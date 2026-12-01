"""Recognize plates in arbitrary images without ground-truth inputs."""

import argparse
import json
import logging
import math
from pathlib import Path
import cv2
import numpy as np
import torch

from .geometry import cxcywh_to_xyxy
from .inference import decode_regions, fuse_predictions, suppress_duplicate_boxes
from .model import PlateModel
from .tokenizer import Tokenizer
from .image_input import (DEFAULT_LIMITS, ImageInputError, ImageLimits,
                          prepare_image, resized_shape)


def validate_threshold(threshold):
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ImageInputError('INVALID_THRESHOLD', 'Threshold must be finite and in [0, 1]')


@torch.inference_mode()
def predict(model, tokenizer, image_path, image_size, threshold, device="cuda", protocol=None,
            *, color_order='BGR', float_range='auto', limits=DEFAULT_LIMITS):
    """Recognize a local file or HW/HWC NumPy image; array color defaults to BGR."""
    validate_threshold(threshold)
    image = prepare_image(image_path, color_order=color_order, float_range=float_range, limits=limits)
    h, w = image.shape[:2]
    nh, nw = resized_shape(h, w, image_size)
    oh, ow = image_size
    scale = min(oh/h, ow/w)
    rgb = cv2.cvtColor(cv2.resize(image,(nw,nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB).astype(np.float32)/255
    canvas = np.zeros((oh,ow,3),dtype=np.float32)
    canvas[:nh,:nw] = (rgb-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
    images = torch.from_numpy(canvas).permute(2,0,1)[None].to(device)
    valid = torch.zeros(1,oh,ow,dtype=torch.bool,device=device)
    valid[:,:nh,:nw] = True
    with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda"):
        output = model(images,valid)
        if model.native_roi:
            from .native_roi import attach_native_context
            attach_native_context(output,[{'native_image':cv2.cvtColor(image,cv2.COLOR_BGR2RGB),'resized_size':(nh,nw)}],image_size)
        scores = output["logits"][0].float().softmax(-1)[:,1]
        queries = (scores>=threshold).nonzero().flatten()
        if not len(queries):
            return []
        batch_ids = torch.zeros_like(queries)
        if protocol:
            texts,confidences,hits = decode_regions(model, output, batch_ids, queries, tokenizer, protocol)
        else:
            memory,mask,province = model.regions(output,batch_ids,output["quads"][0,queries],output["instances"][0,queries],return_province=True)
            texts,confidences,hits = model.text.generate(memory,tokenizer,mask,province_bias=model.province_bias(province))
    factors = torch.tensor([ow*w/nw,oh*h/nh], dtype=torch.float32, device=device)
    results = []
    for q,text,confidence,hit in zip(queries,texts,confidences,hits):
        quad = output["quads"][0,q].float()*factors
        box = cxcywh_to_xyxy(output["boxes"][0,q].float())*factors.repeat(2)
        results.append({"query":int(q),"presence_confidence":float(scores[q]),"text":text,
                        "text_confidence":float(confidence),"length_limit_hit":bool(hit),
                        "bbox_xyxy":box.cpu().tolist(),"quad":quad.cpu().tolist()})
    return results


def predict_multiscale(model, tokenizer, image_path, protocol, threshold, device='cuda', dedup_iou=None,
                       *, color_order='BGR', float_range='auto', limits=DEFAULT_LIMITS):
    validate_threshold(threshold)
    sizes = protocol.get('scales') or [protocol['image_size']]
    for size in sizes:
        resized_shape(1, 1, size)
    image = prepare_image(image_path, color_order=color_order, float_range=float_range, limits=limits)
    records = []
    for size in sizes:
        predictions = predict(model, tokenizer, image, size, .05, device, protocol=protocol, limits=limits)
        for pred in predictions:
            x1, y1, x2, y2 = pred['bbox_xyxy']
            pred['box'] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
            pred['detection_score'] = pred['presence_confidence']
            pred['score'] = pred['detection_score'] * pred['text_confidence'] ** protocol.get('text_score_weight', 0.)
        records.append([{'image_id': 'input', 'gt': [], 'pred': predictions}])
    fused = records[0]
    for record in records[1:]:
        fused = fuse_predictions(fused, record, protocol.get('text_score_weight', 0.))
    predictions = [p for p in fused[0]['pred'] if p['score'] >= threshold]
    dedup_iou = protocol.get('dedup_iou', 0.) if dedup_iou is None else dedup_iou
    if dedup_iou:
        predictions = suppress_duplicate_boxes(predictions, dedup_iou)
    for pred in predictions:
        pred['presence_confidence'] = pred['detection_score']
        pred.pop('box')
    return predictions


def recognize_files(paths, recognize, *, limits=DEFAULT_LIMITS):
    """Keep per-file input/runtime failures distinct from valid empty scenes."""
    records = []
    for path in paths:
        record = {'image': str(path), 'predictions': []}
        try:
            image = prepare_image(path, limits=limits)
            predictions = recognize(image)
            record.update(predictions=predictions, status='ok' if predictions else 'no_plates')
        except ImageInputError as error:
            record.update(status='input_error', error={'code': error.code, 'message': str(error)})
        except (torch.OutOfMemoryError, MemoryError):
            record.update(status='inference_error', error={'code': 'OUT_OF_MEMORY',
                          'message': 'Insufficient device memory; use CPU or a smaller inference configuration'})
        except (cv2.error, RuntimeError) as error:
            logging.exception('Inference failed for %s', path)
            record.update(status='inference_error', error={'code': 'INFERENCE_FAILED',
                                                         'message': 'Image inference failed; see the diagnostic log'})
        records.append(record)
    return records


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--threshold",type=float)
    parser.add_argument('--protocol', type=Path, help='Explicit inference protocol JSON; exported protocols are used automatically')
    parser.add_argument('--device', choices=['cuda', 'cpu', 'xpu'], default='cuda')
    parser.add_argument('--threads', type=int, default=8, help='CPU thread count')
    parser.add_argument('--dedup-iou', type=float, default=None,
                        help='Optional post-fusion duplicate suppression IoU; 0 disables it')
    parser.add_argument('--max-file-mib', type=int, default=64)
    parser.add_argument('--max-pixels', type=int, default=40_000_000)
    parser.add_argument('--max-side', type=int, default=32768)
    args=parser.parse_args()
    try:
        limits = ImageLimits(args.max_file_mib * 1024 * 1024, args.max_pixels, args.max_side)
        if args.threads <= 0:
            raise ValueError('Thread count must be positive')
        if args.threshold is not None:
            validate_threshold(args.threshold)
        if args.dedup_iou is not None:
            validate_threshold(args.dedup_iou)
        if not args.input.exists():
            raise ValueError('Input path does not exist')
        paths = sorted(p for p in args.input.iterdir() if p.is_file()) if args.input.is_dir() else [args.input]
        if not paths:
            raise ValueError('Input directory contains no files')
        if not args.input.is_dir():
            # Reject invalid single-file input before loading a large model.
            prepare_image(args.input, limits=limits)
        if args.device != 'cpu' and not getattr(torch, args.device).is_available():
            raise ValueError(f'Requested {args.device} device is unavailable; select --device cpu')
    except (ValueError, OSError) as error:
        parser.error(str(error))
    torch.set_num_threads(args.threads)
    try:
        checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
        tokenizer=Tokenizer(**checkpoint["vocabulary"])
        model=PlateModel(len(tokenizer),pretrained=False,**checkpoint["model_config"]).to(args.device).eval()
        model.load_state_dict(checkpoint["model"])
        protocol = json.loads(args.protocol.read_text()) if args.protocol else checkpoint.get('inference_protocol')
    except Exception as error:
        logging.exception('Model initialization failed')
        parser.exit(2, f'Model initialization failed ({type(error).__name__}); check checkpoint, protocol and device.\n')
    threshold=args.threshold if args.threshold is not None else (protocol.get('threshold', .5) if protocol else checkpoint.get("threshold",.5))
    dedup_iou=args.dedup_iou if args.dedup_iou is not None else (protocol.get('dedup_iou', 0.) if protocol else 0.)
    try:
        validate_threshold(threshold)
        validate_threshold(dedup_iou)
    except ImageInputError as error:
        parser.error(str(error))
    def recognize(path):
        if protocol:
            return predict_multiscale(model,tokenizer,path,protocol,threshold,args.device,dedup_iou=dedup_iou,limits=limits)
        predictions=predict(model,tokenizer,path,checkpoint["image_size"],threshold,args.device,limits=limits)
        return suppress_duplicate_boxes(predictions,dedup_iou) if dedup_iou else predictions
    records=recognize_files(paths, recognize, limits=limits)
    try:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(records,ensure_ascii=True,indent=2)+"\n")
    except OSError as error:
        parser.exit(2, f'Cannot save output: {error}\n')
    print(f"Saved predictions for {len(paths)} images to {args.output}")
    if any(record['status'].endswith('error') for record in records):
        parser.exit(1, 'Some inputs failed; see per-image errors in the output JSON.\n')


if __name__=="__main__":
    main()
