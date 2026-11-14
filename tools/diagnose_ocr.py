"""Compare matched GT/predicted regions and teacher-forced/free-running OCR."""

import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from lpr.data import PlateDataset,collate,move_targets
from lpr.evaluate import edit_distance
from lpr.geometry import box_iou,cxcywh_to_xyxy
from lpr.losses import match
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',default='runs/mixed_pilot/best.pt')
    parser.add_argument('--manifest',default='data/manifests/project80/val_preview.jsonl')
    parser.add_argument('--output',type=Path,default=Path('runs/mixed_pilot/ocr_diagnostic.json'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    tokenizer=Tokenizer(**state['vocabulary'])
    model=PlateModel(len(tokenizer),pretrained=False,**state['model_config']).cuda().eval()
    model.load_state_dict(state['model'])
    dataset=PlateDataset(args.manifest,tuple(state['image_size']))
    loader=DataLoader(dataset,batch_size=4,num_workers=2,pin_memory=True,collate_fn=collate)
    rows=[];correct=0;tokens_total=0;padding_preds=0;confident=0
    for images,masks,targets in loader:
        images,masks=images.cuda(),masks.cuda();targets=move_targets(targets,'cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(images,masks)
            pairs=match(out,targets)
            batches=[];queries=[];gt_quads=[];texts=[];image_ids=[]
            scores=out['logits'].float().softmax(-1)[...,1]
            for b,((src,dst),target) in enumerate(zip(pairs,targets)):
                nh,nw=target['resized_size'];height,width=state['image_size']
                invalid=(out['boxes'][b,:,0]>=nw/width)|(out['boxes'][b,:,1]>=nh/height)
                padding_preds+=int(((scores[b]>=.9)&invalid).sum())
                confident+=int((scores[b]>=.9).sum())
                eligible=target['text_valid'][dst];src,dst=src[eligible],dst[eligible]
                if len(src):
                    batches.append(torch.full_like(src,b));queries.append(src);gt_quads.append(target['quads'][dst])
                    texts.extend(target['texts'][int(i)] for i in dst)
                    image_ids.extend([target['image_id']]*len(src))
            if not texts:continue
            bi,qi=torch.cat(batches),torch.cat(queries)
            condition=out['instances'][bi,qi]
            memory,valid=model.regions(out,bi,torch.cat(gt_quads),condition)
            expected=tokenizer.encode(texts,'cuda')
            logits=model.text(expected[:,:-1],memory,valid)
            mask=expected[:,1:]!=tokenizer.PAD
            correct+=int(((logits.argmax(-1)==expected[:,1:])&mask).sum())
            tokens_total+=int(mask.sum())
            gt_text,_,_=model.text.generate(memory,tokenizer,valid)
            memory,valid=model.regions(out,bi,out['quads'][bi,qi],condition)
            pred_text,_,_=model.text.generate(memory,tokenizer,valid)
        for image_id,text,gt,pred in zip(image_ids,texts,gt_text,pred_text):
            rows.append({'image_id':image_id,'target':text,'gt_region_text':gt,'predicted_region_text':pred})
    summary={'checkpoint_step':state['step'],'readable_instances':len(rows),'teacher_forced_gt_token_accuracy':correct/max(tokens_total,1),
             'free_gt_region_exact':sum(r['target']==r['gt_region_text'] for r in rows)/max(len(rows),1),
             'free_predicted_region_exact':sum(r['target']==r['predicted_region_text'] for r in rows)/max(len(rows),1),
             'free_gt_region_cer':sum(edit_distance(r['target'],r['gt_region_text']) for r in rows)/max(sum(len(r['target']) for r in rows),1),
             'free_predicted_region_cer':sum(edit_distance(r['target'],r['predicted_region_text']) for r in rows)/max(sum(len(r['target']) for r in rows),1),
             'foreground_predictions_at_0_9':confident,'foreground_predictions_centered_in_padding':padding_preds,
             'protocol':'GT-region diagnostic uses the same geometrically matched normal-query condition. It is not E2E evaluation.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'summary':summary,'samples':rows},ensure_ascii=True,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    print(json.dumps(rows[:8],ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':main()
