"""Render every evaluation-preview case for individual visual annotation review."""

import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,default=Path('data/manifests/project80/val_preview.jsonl'))
    parser.add_argument('--output',type=Path,default=Path('data/audits/val_preview_individual'))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    records=[json.loads(line) for line in args.manifest.read_text().splitlines()]
    font_path='data/audits/NotoSansCJKsc-Regular.otf'
    font=ImageFont.truetype(font_path,21)
    small=ImageFont.truetype(font_path,16)
    cards=[]
    for index,record in enumerate(records):
        image=cv2.imread(record['image_path'])
        h,w=image.shape[:2]
        scale=min(960/w,640/h)
        sw,sh=round(w*scale),round(h*scale)
        scene=cv2.resize(image,(sw,sh))
        for j,obj in enumerate(record['objects']):
            points=(np.float32(obj['quad'])*scale).round().astype(np.int32)
            cv2.polylines(scene,[points],True,(0,255,0),2)
            cv2.putText(scene,str(j),tuple(points[0]+(0,-5)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
        card=Image.new('RGB',(960,932),(24,24,24))
        draw=ImageDraw.Draw(card)
        draw.text((8,2),f"Case {index:03d} | {record['source']} | GT {len(record['objects'])}",font=font,fill='white')
        card.paste(Image.fromarray(cv2.cvtColor(scene,cv2.COLOR_BGR2RGB)),((960-sw)//2,36))
        for j,obj in enumerate(record['objects']):
            quad=np.float32(obj['quad'])
            dst=np.float32([[0,0],[311,0],[311,69],[0,69]])
            crop=cv2.warpPerspective(image,cv2.getPerspectiveTransform(quad,dst),(312,70))
            x=(j%3)*320;y=680+(j//3)*110
            card.paste(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),(x,y))
            draw.text((x+3,y+70),f"{j}: {obj['text'] or '<missing>'}",font=font,fill=(255,255,255))
            if not obj['text_valid']:
                draw.text((x+3,y+94),'OCR masked',font=small,fill=(255,160,80))
        draw.text((8,912),f"Original {w}x{h}; scene scale {scale:.3f}. Green = source GT only.",font=small,fill=(180,180,180))
        card.save(args.output/f'case_{index:03d}.jpg',quality=96)
        cards.append(card)
    for start in range(0,len(cards),4):
        sheet=Image.new('RGB',(1920,1864),(0,0,0))
        for j,card in enumerate(cards[start:start+4]):
            sheet.paste(card,((j%2)*960,(j//2)*932))
        sheet.save(args.output/f'page_{start//4:03d}.jpg',quality=96)
    (args.output/'records.json').write_text(json.dumps(records,ensure_ascii=True,indent=2))
    print(f'Rendered all {len(records)} cases individually and {math.ceil(len(records)/4)} indexed review pages.')


if __name__=='__main__':main()
