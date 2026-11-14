"""Create local-only full-scene and plate-crop contact sheets."""

import argparse
import json
from pathlib import Path
import random
import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/raw/CRPD_multi"))
    p.add_argument("--output", type=Path, default=Path("data/audits/visual"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    records, tiles, crops = [], [], []
    for split in ["train", "val", "test"]:
        paths = sorted((args.root / split / "images").glob("*.jpg"))
        for path in rng.sample(paths, min(6, len(paths))):
            image = cv2.imread(str(path))
            h, w = image.shape[:2]
            annotations = []
            for index, line in enumerate((args.root / split / "labels" / (path.stem + ".txt")).read_text(encoding="utf-8-sig").splitlines()):
                parts = line.split()
                quad = np.array(list(map(float, parts[:8])), dtype=np.float32).reshape(4, 2)
                text = parts[9] if len(parts) > 9 else ""
                annotations.append({"quad": quad.tolist(), "text": text})
                dst = np.float32([[0, 0], [255, 0], [255, 63], [0, 63]])
                crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, dst), (256, 64))
                crop = cv2.copyMakeBorder(crop, 24, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(crop, f"{len(records)}:{index} type={parts[8]}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
                crops.append(crop)
            scale = min(640 / w, 420 / h)
            tile = np.zeros((448, 640, 3), dtype=np.uint8)
            resized = cv2.resize(image, (round(w * scale), round(h * scale)))
            tile[:resized.shape[0], :resized.shape[1]] = resized
            for index, obj in enumerate(annotations):
                quad = (np.array(obj["quad"]) * scale).round().astype(np.int32)
                cv2.polylines(tile, [quad], True, (0,255,0), 2)
                for corner, point in enumerate(quad):
                    cv2.circle(tile, tuple(point), 3, (0,0,255), -1)
                    cv2.putText(tile, str(corner), tuple(point), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,255,255), 1)
                cv2.putText(tile, str(index), tuple(quad[0] + (0,-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            cv2.putText(tile, f"{len(records)} {split} {path.stem} plates={len(annotations)}", (8, 438), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            records.append({"image_index":len(records), "split":split,"image":str(path),"objects":annotations})
            tiles.append(tile)
    for page in range(3):
        selected = tiles[page*6:(page+1)*6]
        sheet = np.concatenate([np.concatenate(selected[i:i+2], axis=1) for i in range(0,len(selected),2)],axis=0)
        cv2.imwrite(str(args.output / f"scenes_{page}.jpg"),sheet)
    for page in range((len(crops)+19)//20):
        selected = crops[page*20:(page+1)*20]
        selected += [np.zeros_like(crops[0])] * ((-len(selected)) % 4)
        sheet = np.concatenate([np.concatenate(selected[i:i+4],axis=1) for i in range(0,len(selected),4)],axis=0)
        cv2.imwrite(str(args.output / f"crops_{page}.jpg"),sheet)
    (args.output / "samples.json").write_text(json.dumps(records,ensure_ascii=True,indent=2))
    print(f"Rendered {len(records)} scenes and {len(crops)} plate crops at {args.output}")


if __name__ == "__main__":
    main()
