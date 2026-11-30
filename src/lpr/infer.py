"""Recognize plates in arbitrary images without ground-truth inputs."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch

from .geometry import cxcywh_to_xyxy
from .inference import decode_regions, fuse_predictions, suppress_duplicate_boxes
from .model import PlateModel
from .tokenizer import Tokenizer


@torch.inference_mode()
def predict(model, tokenizer, image_path, image_size, threshold, device="cuda", protocol=None):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot decode image {image_path}")
    h, w = image.shape[:2]
    oh, ow = image_size
    scale = min(oh/h, ow/w)
    nh, nw = round(h*scale), round(w*scale)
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


def predict_multiscale(model, tokenizer, image_path, protocol, threshold, device='cuda', dedup_iou=None):
    records = []
    for size in protocol.get('scales', [protocol['image_size']]):
        predictions = predict(model, tokenizer, image_path, size, .05, device, protocol=protocol)
        for pred in predictions:
            x1, y1, x2, y2 = pred['bbox_xyxy']
            pred['box'] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
            pred['detection_score'] = pred['presence_confidence']
            pred['score'] = pred['detection_score'] * pred['text_confidence'] ** protocol.get('text_score_weight', 0.)
        records.append([{'image_id': str(image_path), 'gt': [], 'pred': predictions}])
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
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    tokenizer=Tokenizer(**checkpoint["vocabulary"])
    model=PlateModel(len(tokenizer),pretrained=False,**checkpoint["model_config"]).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])
    protocol = json.loads(args.protocol.read_text()) if args.protocol else checkpoint.get('inference_protocol')
    threshold=args.threshold if args.threshold is not None else (protocol.get('threshold', .5) if protocol else checkpoint.get("threshold",.5))
    dedup_iou=args.dedup_iou if args.dedup_iou is not None else (protocol.get('dedup_iou', 0.) if protocol else 0.)
    def recognize(path):
        if protocol:
            return predict_multiscale(model,tokenizer,path,protocol,threshold,args.device,dedup_iou=dedup_iou)
        predictions=predict(model,tokenizer,path,checkpoint["image_size"],threshold,args.device)
        return suppress_duplicate_boxes(predictions,dedup_iou) if dedup_iou else predictions
    paths=sorted(p for p in args.input.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"}) if args.input.is_dir() else [args.input]
    records=[{"image":str(path),"predictions":recognize(path)} for path in paths]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(records,ensure_ascii=True,indent=2)+"\n")
    print(f"Saved predictions for {len(paths)} images to {args.output}")


if __name__=="__main__":
    main()
