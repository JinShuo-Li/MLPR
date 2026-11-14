"""Canonical manifest loading, paired image/geometry transforms, and collation."""

import json
from pathlib import Path
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import xyxy_to_cxcywh


class PlateDataset(Dataset):
    def __init__(self, manifest, image_size=(384, 640), augment=False, limit=None, allow_source_coverage=False, synthetic_probability=0.0, augmentation=None, include_native=False):
        self.records = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
        if limit:
            self.records = self.records[:limit]
        self.image_size, self.augment = image_size, augment
        self.allow_source_coverage = allow_source_coverage
        self.synthetic_probability = synthetic_probability
        self.augmentation = augmentation
        self.include_native = include_native
        self.reserved_synthetic_identities = set()
        if augment and (augmentation or {}).get('synthetic_city_o_probability',0):
            heldout=Path('data/validation/independent_v1')
            for name in ['val_all.jsonl','val_green_control.jsonl']:
                for row in map(json.loads,(heldout/name).read_text().splitlines()):
                    self.reserved_synthetic_identities.update(o['text'] for o in row['objects'] if o.get('text_valid'))

    def compose(self, record, image):
        """Known-complete procedural scenes made only from annotated plate pixels."""
        target_h,target_w=self.image_size
        scale=min(target_h/image.shape[0],target_w/image.shape[1])
        oh,ow=round(image.shape[0]*scale),round(image.shape[1]*scale)
        color = np.random.uniform(35, 170, (1, 1, 3))
        background = np.clip(color + np.random.normal(0, 8, (oh, ow, 3)), 0, 255).astype(np.uint8)
        for _ in range(12):
            a = (random.randrange(ow), random.randrange(oh))
            b = (random.randrange(ow), random.randrange(oh))
            cv2.line(background, a, b, tuple(int(x) for x in np.random.randint(30, 210, 3)), random.randint(1, 8))
        candidates = [obj for obj in record["objects"] if obj["text_valid"]]
        count = random.randint(0, 6) if candidates and ow>=128 and oh>=96 else 0
        objects = []
        columns=3 if ow>=600 else 2
        rows=3 if columns==2 else 2
        cell_width,cell_height=ow//columns,oh//rows
        cells = random.sample(range(columns*rows), count)
        for cell in cells:
            obj = random.choice(candidates)
            source_image = image
            text = obj['text']
            src = np.float32(obj["quad"])
            city_o = False
            if (self.augmentation or {}).get('synthetic_city_o_probability',0) and '\u4e00'<=text[0]<='\u9fff' and random.random()<self.augmentation['synthetic_city_o_probability']:
                from .city_o import render_city_o
                source_image,text=render_city_o(text[0],self.reserved_synthetic_identities)
                src=np.float32([[0,0],[439,0],[439,139],[0,139]])
                city_o=True
            maximum_width=min(205,cell_width-12)
            pw = random.randint(min(90,maximum_width),maximum_width)
            ratio = np.linalg.norm(src[1] - src[0]) / max(np.linalg.norm(src[3] - src[0]), 1)
            ph = max(10,min(80,cell_height-16,round(pw/ratio)))
            x = (cell % columns) * cell_width + random.randint(3,max(3,cell_width-pw-3))
            y = (cell // columns) * cell_height + random.randint(8,max(8,cell_height-ph-8))
            dst = np.float32([[x,y],[x+pw,y],[x+pw,y+ph],[x,y+ph]])
            dst += np.random.uniform(-2,2,dst.shape).astype(np.float32)
            transform = cv2.getPerspectiveTransform(src, dst)
            foreground = cv2.warpPerspective(source_image, transform, (ow, oh))
            mask = np.zeros((oh, ow), dtype=np.uint8)
            cv2.fillConvexPoly(mask, dst.round().astype(np.int32), 1)
            background[mask.astype(bool)] = foreground[mask.astype(bool)]
            objects.append({**obj, "quad": dst.tolist(), "instance_id": str(len(objects)), 'text':text,
                            **({'synthetic_city_o':True} if city_o else {})})
        return {**record, "image_id": record["image_id"] + "/synthetic", "objects": objects,
                "coverage": "complete", "background_supervision": True, "ignore_polygons": []}, background

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = cv2.imread(record["image_path"])
        if image is None:
            raise ValueError(f"Cannot decode image {record['image_id']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.synthetic_probability and random.random() < self.synthetic_probability:
            record, image = self.compose(record, image)
        if self.augment and self.augmentation:
            from .augmentation import augment_geometry
            record, image = augment_geometry(record, image, self.augmentation)
        if self.include_native and self.augment and self.augmentation:
            from .augmentation import augment_rgb
            image = augment_rgb(image,self.augmentation)
        native_image = np.ascontiguousarray(image) if self.include_native else None
        h, w = image.shape[:2]
        oh, ow = self.image_size
        scale = min(oh / h, ow / w)
        nh, nw = round(h * scale), round(w * scale)
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        if self.augment and self.augmentation and not self.include_native:
            from .augmentation import augment_rgb
            image = augment_rgb(image, self.augmentation)
        elif self.augment and not self.include_native:
            image = np.clip(image.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-12, 12), 0, 255).astype(np.uint8)
        # Bottom/right padding gives a simple auditable image-to-model transform.
        canvas = np.zeros((oh, ow, 3), dtype=np.float32)
        mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
        canvas[:nh, :nw] = (image.astype(np.float32) / 255 - mean) / std
        valid = np.zeros((oh, ow), dtype=bool)
        valid[:nh, :nw] = True
        objects = [obj for obj in record["objects"] if not obj.get("ignore_detection", False)]
        ignored_polygons = list(record.get("ignore_polygons", [])) + [obj["quad"] for obj in record["objects"] if obj.get("ignore_detection",False)]
        ignore_boxes = []
        for polygon in ignored_polygons:
            points = torch.tensor(polygon,dtype=torch.float32).reshape(-1,2)
            points *= torch.tensor([nw / w / ow, nh / h / oh])
            ignore_boxes.append(torch.cat((points.amin(0),points.amax(0))))
        quads = torch.tensor([obj["quad"] for obj in objects], dtype=torch.float32).reshape(-1, 4, 2)
        quads *= torch.tensor([nw / w / ow, nh / h / oh])
        if len(objects):
            xyxy = torch.cat((quads.amin(1), quads.amax(1)), 1)
        else:
            xyxy = torch.empty((0, 4))
        source_ok = record.get("coverage") == "source_declared" and self.allow_source_coverage
        target = {
            "boxes": xyxy_to_cxcywh(xyxy), "quads": quads,
            "ignore_boxes": torch.stack(ignore_boxes) if ignore_boxes else torch.empty(0,4),
            "valid_extent": torch.tensor([nw/ow,nh/oh],dtype=torch.float32),
            "quad_valid": torch.tensor([obj.get("quad_valid", True) for obj in objects], dtype=torch.bool),
            "texts": [obj["text"] for obj in objects],
            "text_valid": torch.tensor([obj["text_valid"] for obj in objects], dtype=torch.bool),
            "types": torch.tensor([obj.get("type", -1) for obj in objects], dtype=torch.long),
            "background_supervision": bool(record.get("background_supervision", False) or source_ok),
            "duplicate_background": not bool(record.get("background_supervision", False) or source_ok),
            "image_id": record["image_id"], "image_path": record["image_path"],
            "original_size": (h, w), "resized_size": (nh, nw),
        }
        if self.include_native:
            target['native_image'] = native_image
        return torch.from_numpy(canvas).permute(2, 0, 1), torch.from_numpy(valid), target


def collate(batch):
    images, masks, targets = zip(*batch)
    return torch.stack(images), torch.stack(masks), list(targets)


def move_targets(targets, device):
    return [{k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in target.items()} for target in targets]
