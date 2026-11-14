"""Render training-only paired geometry previews without changing source labels."""

from collections import defaultdict
import json
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml

from lpr.augmentation import augment_geometry, augment_rgb
from lpr.sampling import province_balanced_weights


def main():
    config = yaml.safe_load(Path('configs/augmentation_80k.yaml').read_text())
    rows = [json.loads(l) for l in Path('data/manifests/project80/train.jsonl').read_text().splitlines()]
    _, sampling = province_balanced_weights(rows, config['source_probabilities'], **config['province_sampling'])
    out = Path('data/audits/augmentation_80k'); out.mkdir(parents=True,exist_ok=True)
    (out/'sampling.json').write_text(json.dumps(sampling,ensure_ascii=True,indent=2)+'\n')
    by_source = defaultdict(list)
    for row in rows:
        by_source[row['source']].append(row)
    random.seed(config['seed']); np.random.seed(config['seed'])
    selected = [random.choice(by_source[source]) for source in sorted(by_source)]
    page = Image.new('RGB',(1200,len(selected)*350),'#151515');draw=ImageDraw.Draw(page)
    for index,row in enumerate(selected):
        image = cv2.cvtColor(cv2.imread(row['image_path']),cv2.COLOR_BGR2RGB)
        changed,augmented = augment_geometry(row,image,dict(config['augmentation'],crop_probability=1,rotation_probability=1))
        augmented = augment_rgb(augmented,config['augmentation'])
        for col,(r,im) in enumerate([(row,image),(changed,augmented)]):
            panel=Image.fromarray(im);panel.thumbnail((580,300));s=panel.width/im.shape[1]
            x=col*600+(600-panel.width)//2;y=index*350+32;page.paste(panel,(x,y))
            draw.text((col*600+10,index*350+8),r['source']+(' / original' if col==0 else ' / crop + rotation + RGB'),fill='white')
            for obj in r['objects']:
                q=np.asarray(obj['quad'])*s+[x,y];draw.line([tuple(p) for p in q]+[tuple(q[0])],fill='lime',width=2)
            for poly in r.get('ignore_polygons',[]):
                q=np.asarray(poly)*s+[x,y];draw.line([tuple(p) for p in q]+[tuple(q[0])],fill='orange',width=2)
    page.save(out/'paired_preview.jpg',quality=94)
    # Native geometry and immutable target/text correspondence checks on real examples.
    for row in random.sample(rows,1000):
        image=cv2.imread(row['image_path']);changed,image=augment_geometry(row,image,config['augmentation'])
        known={o['instance_id']:o['text'] for o in row['objects']}
        for obj in changed['objects']:
            q=np.asarray(obj['quad']);assert np.isfinite(q).all() and (q>=-1e-3).all()
            assert (q<=[image.shape[1]+1e-3,image.shape[0]+1e-3]).all()
            assert obj['text']==known[obj['instance_id']]
    print('Verified paired geometry/text on 1000 real training images; preview:',out/'paired_preview.jpg')
    print(json.dumps(sampling,ensure_ascii=True))


if __name__ == '__main__':
    main()
