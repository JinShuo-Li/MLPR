"""Render source samples with native-script data labels for local visual inspection."""

import argparse
import json
from pathlib import Path
import random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare_dataset import parse_ccpd, parse_crpd, assess_object


def render(records, output, font_path):
    output.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype(str(font_path),20)
    crops=[]
    audit=[]
    for number, record in enumerate(records):
        path=Path(record["image_path"])
        image=cv2.imread(str(path))
        if image is None:
            continue
        for index,obj in enumerate(record["objects"]):
            quad=np.float32(obj["quad"])
            dst=np.float32([[0,0],[255,0],[255,63],[0,63]])
            crop=cv2.warpPerspective(image,cv2.getPerspectiveTransform(quad,dst),(256,64))
            canvas=Image.new("RGB",(288,116),(20,20,20))
            canvas.paste(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),(0,0))
            draw=ImageDraw.Draw(canvas)
            draw.text((3,66),obj["text"] or "<missing>",font=font,fill=(255,255,255))
            draw.text((3,92),f"{number}:{index} OCR={'valid' if obj['text_valid'] else 'masked'}",fill=(80,230,100) if obj["text_valid"] else (255,160,80))
            crops.append(canvas)
        audit.append({"index":number,"image":str(path),"source":record["source"],"objects":record["objects"]})
    for page in range((len(crops)+23)//24):
        chosen=crops[page*24:(page+1)*24]
        sheet=Image.new("RGB",(288*4,116*((len(chosen)+3)//4)))
        for i,crop in enumerate(chosen):
            sheet.paste(crop,((i%4)*288,(i//4)*116))
        sheet.save(output/f"labels_{page:02d}.jpg",quality=95)
    (output/"samples.json").write_text(json.dumps(audit,ensure_ascii=True,indent=2))
    print(f"Rendered {len(crops)} labeled plate crops from {len(audit)} scenes: {output}")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--output",type=Path,default=Path("data/audits/expanded"))
    parser.add_argument("--font",type=Path,default=Path("data/audits/NotoSansCJKsc-Regular.otf"))
    args=parser.parse_args()
    rng=random.Random(42)
    records=[]
    if args.manifest:
        all_records=[json.loads(line) for line in args.manifest.read_text().splitlines()]
        for source in sorted({r["source"] for r in all_records}):
            candidates=[r for r in all_records if r["source"]==source]
            records.extend(rng.sample(candidates,min(8,len(candidates))))
            worst=sorted(candidates,key=lambda r:min(obj["quality"]["laplacian_variance"] for obj in r["objects"]))[:4]
            records.extend(worst)
    else:
        sources=[("crpd_multi",Path("data/raw/CRPD_multi/train/images")),
                 ("crpd_double",Path("data/raw/CRPD_double/train/images")),
                 ("ccpd_green",Path("data/raw/CCPD2020/ccpd_green/train"))]
        for source,directory in sources:
            paths=sorted(directory.glob("*.jpg"))
            for path in rng.sample(paths,min(6,len(paths))):
                image=cv2.imread(str(path))
                objects=parse_ccpd(path) if source.startswith("ccpd") else parse_crpd(directory.parent/"labels"/(path.stem+".txt"))
                objects=[assess_object(obj,image,(512,896)) for obj in objects]
                records.append({"image_path":str(path),"objects":objects,"source":source})
    render(records,args.output,args.font)


if __name__=="__main__":
    main()
