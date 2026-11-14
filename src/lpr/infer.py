"""Recognize plates in arbitrary images without ground-truth inputs."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch

from .geometry import cxcywh_to_xyxy
from .model import PlateModel
from .tokenizer import Tokenizer


@torch.inference_mode()
def predict(model, tokenizer, image_path, image_size, threshold, device="cuda"):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot decode image {image_path}")
    h, w = image.shape[:2]
    oh, ow = image_size
    scale = min(oh/h, ow/w)
    nh, nw = round(h*scale), round(w*scale)
    rgb = cv2.cvtColor(cv2.resize(image,(nw,nh)),cv2.COLOR_BGR2RGB).astype(np.float32)/255
    canvas = np.zeros((oh,ow,3),dtype=np.float32)
    canvas[:nh,:nw] = (rgb-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
    images = torch.from_numpy(canvas).permute(2,0,1)[None].to(device)
    valid = torch.zeros(1,oh,ow,dtype=torch.bool,device=device)
    valid[:,:nh,:nw] = True
    with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda"):
        output = model(images,valid)
        scores = output["logits"][0].float().softmax(-1)[:,1]
        queries = (scores>=threshold).nonzero().flatten()
        if not len(queries):
            return []
        batch_ids = torch.zeros_like(queries)
        memory,mask = model.regions(output,batch_ids,output["quads"][0,queries],output["instances"][0,queries])
        texts,confidences,hits = model.text.generate(memory,tokenizer,mask)
    factors = output["boxes"].new_tensor([ow*w/nw,oh*h/nh])
    results = []
    for q,text,confidence,hit in zip(queries,texts,confidences,hits):
        quad = output["quads"][0,q].float()*factors
        box = cxcywh_to_xyxy(output["boxes"][0,q].float())*factors.repeat(2)
        results.append({"query":int(q),"presence_confidence":float(scores[q]),"text":text,
                        "text_confidence":float(confidence),"length_limit_hit":bool(hit),
                        "bbox_xyxy":box.cpu().tolist(),"quad":quad.cpu().tolist()})
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--threshold",type=float)
    args=parser.parse_args()
    torch.set_num_threads(8)
    checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    tokenizer=Tokenizer(**checkpoint["vocabulary"])
    model=PlateModel(len(tokenizer),pretrained=False,**checkpoint["model_config"]).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    threshold=args.threshold if args.threshold is not None else checkpoint.get("threshold",.5)
    paths=sorted(p for p in args.input.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"}) if args.input.is_dir() else [args.input]
    records=[{"image":str(path),"predictions":predict(model,tokenizer,path,checkpoint["image_size"],threshold)} for path in paths]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(records,ensure_ascii=True,indent=2)+"\n")
    print(f"Saved predictions for {len(paths)} images to {args.output}")


if __name__=="__main__":
    main()
