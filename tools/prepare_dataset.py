"""Quality-screen author data, preserve split provenance, and assemble training manifests."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import time

import cv2
import numpy as np
import requests
from lpr.tokenizer import Tokenizer

# Machine-readable character maps follow the CCPD author specification.
PROVINCES = json.loads('["\u7696","\u6caa","\u6d25","\u6e1d","\u5180","\u664b","\u8499","\u8fbd","\u5409","\u9ed1","\u82cf","\u6d59","\u4eac","\u95fd","\u8d63","\u9c81","\u8c6b","\u9102","\u6e58","\u7ca4","\u6842","\u743c","\u5ddd","\u8d35","\u4e91","\u85cf","\u9655","\u7518","\u9752","\u5b81","\u65b0","\u8b66","\u5b66","O"]')
LETTERS = list("ABCDEFGHJKLMNPQRSTUVWXYZO")
ALNUM = list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789O")


def parse_ccpd(path):
    fields = path.stem.split("-")
    if len(fields) != 7:
        raise ValueError("filename_field_count")
    # The author format starts at BR and proceeds BR, BL, TL, TR.
    corners = np.array([[float(x) for x in vertex.split("&")] for vertex in fields[3].split("_")], dtype=np.float32)
    if corners.shape != (4, 2):
        raise ValueError("corner_count")
    indices = [int(x) for x in fields[4].split("_")]
    if len(indices) not in (7, 8):
        raise ValueError("text_length")
    try:
        text = PROVINCES[indices[0]] + LETTERS[indices[1]] + "".join(ALNUM[x] for x in indices[2:])
    except (IndexError, ValueError):
        raise ValueError("character_index") from None
    if any(index < 0 for index in indices):
        raise ValueError("negative_character_index")
    return [{"quad": corners[[2, 3, 0, 1]].tolist(), "text": text, "text_valid": "O" not in text, "type": -1}]


def parse_crpd(label_path):
    objects = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = re.split(r"[\s,]+", line.strip(), maxsplit=9)
        if len(fields) == 9:
            fields.append("")
        if len(fields) != 10:
            raise ValueError("annotation_field_count")
        quad = np.array(list(map(float, fields[:8]))).reshape(4, 2)
        original = quad.copy()
        # CRPD road plates have mixed clockwise/counterclockwise conventions.
        # Keep the cyclic polygon, repair winding, then rotate its starting point;
        # do not sort x/y independently. This policy is specific to upright CRPD
        # road scenes and is not applied to rotated CCPD reading coordinates.
        a, b = quad[1] - quad[0], quad[3] - quad[0]
        if a[0] * b[1] - a[1] * b[0] < 0:
            quad = quad[[0,3,2,1]]
        quad = np.roll(quad, -int(quad.sum(1).argmin()), axis=0)
        objects.append({"quad": quad.tolist(), "corner_order_repaired": not np.array_equal(quad,original),
                        "text": fields[9], "type": int(fields[8]), "text_valid": True})
    return objects


def assess_object(obj, image, image_size):
    h, w = image.shape[:2]
    quad = np.float32(obj["quad"])
    if quad.shape != (4,2) or not np.isfinite(quad).all():
        raise ValueError("nonfinite_geometry")
    if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 4:
        raise ValueError("degenerate_geometry")
    if (quad < -2).any() or (quad[:,0] > w + 2).any() or (quad[:,1] > h + 2).any():
        raise ValueError("out_of_image_geometry")
    # Clockwise image-coordinate order must agree with TL,TR,BR,BL.
    a, b = quad[1] - quad[0], quad[3] - quad[0]
    if a[0] * b[1] - a[1] * b[0] <= 0:
        raise ValueError("corner_winding")
    width = float((np.linalg.norm(quad[1]-quad[0]) + np.linalg.norm(quad[2]-quad[3])) / 2)
    height = float((np.linalg.norm(quad[3]-quad[0]) + np.linalg.norm(quad[2]-quad[1])) / 2)
    if width < 12 or height < 4 or not 0.8 <= width / max(height, 1e-6) <= 14:
        raise ValueError("implausible_plate_dimensions")
    destination = np.float32([[0,0],[191,0],[191,47],[0,47]])
    crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, destination), (192,48))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    extreme_fraction = float(((gray < 4) | (gray > 251)).mean())
    model_scale = min(image_size[0] / h, image_size[1] / w)
    reasons = []
    text = obj["text"].strip()
    if not obj["text_valid"] or not 5 <= len(text) <= 16 or any(c in text for c in "?*#$@_~"):
        reasons.append("missing_or_unsupported_text")
    if contrast < 10:
        reasons.append("low_contrast")
    if sharpness < 12:
        reasons.append("severe_blur")
    if extreme_fraction > 0.90:
        reasons.append("severe_exposure")
    if width * model_scale < 40 or height * model_scale < 8:
        reasons.append("insufficient_model_resolution")
    text_reasons=[reason for reason in reasons if reason=='missing_or_unsupported_text']
    if '\u5b57' in text:
        text_reasons.append('unreadable_text_placeholder')
    return {**obj, "text":text, "quad_valid":True, "text_valid":not text_reasons,
            "quality":{"contrast_std":round(contrast,3), "laplacian_variance":round(sharpness,3),
                       "extreme_fraction":round(extreme_fraction,4), "model_height":round(height*model_scale,3),
                       "model_width":round(width*model_scale,3), "ocr_mask_reasons":text_reasons,
                       "pixel_quality_warnings":[reason for reason in reasons if reason not in text_reasons]}}


def process(job):
    path, source, split, label_path, image_size = job
    try:
        data = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("decode_failure")
        objects = parse_ccpd(path) if source.startswith("ccpd") else parse_crpd(label_path)
        if not objects:
            raise ValueError("empty_unknown_coverage_annotations")
        if len(objects) > 16:
            raise ValueError("query_capacity_overflow")
        assessed = [assess_object(obj,image,image_size) for obj in objects]
        # Drop the whole training image, never silently drop a visible object.
        # Evaluation retains difficult but structurally valid annotations.
        for index, obj in enumerate(assessed):
            obj["instance_id"] = str(index)
        return {"schema_version":"1.1", "image_id":f"{source}/{split}/{path.stem}", "image_path":str(path.resolve()),
                "image_sha256":hashlib.sha256(data).hexdigest(), "width":image.shape[1], "height":image.shape[0],
                "source":source, "split":split, "coverage":"partial_or_target_only", "background_supervision":False,
                "objects":assessed,"ignore_polygons":[]}, None
    except (ValueError, IndexError, OSError, cv2.error) as error:
        return None, {"source":source,"split":split,"image_path":str(path),"reason":str(error)}


def get_official_splits(root):
    directory = root / "ccpd_official_splits"
    directory.mkdir(exist_ok=True)
    result = {}
    for split in ["train","val","test"]:
        path = directory / f"{split}.txt"
        if not path.exists():
            archive_copy = root/"CCPD2019"/"splits"/f"{split}.txt"
            if archive_copy.exists():
                path.write_bytes(archive_copy.read_bytes())
            else:
                response = requests.get(f"https://raw.githubusercontent.com/detectRecog/CCPD/master/split/{split}.txt",timeout=90)
                response.raise_for_status(); path.write_bytes(response.content)
        result[split] = {Path(line.strip()).name for line in path.read_text().splitlines() if line.strip()}
    return result


def build_jobs(root, image_size):
    jobs = []
    for source, directory in [("crpd_multi","CRPD_multi"),("crpd_double","CRPD_double")]:
        for split in ["train","val","test"]:
            images = root / directory / split / "images"
            if not images.exists():
                raise FileNotFoundError(images)
            for path in sorted(images.iterdir()):
                if path.suffix.lower() in {".jpg",".jpeg",".png"}:
                    jobs.append((path,source,split,images.parent/"labels"/(path.stem+".txt"),image_size))
    green = root / "CCPD2020" / "ccpd_green"
    for split in ["train","val","test"]:
        paths = sorted((green/split).glob("*.jpg"))
        if not paths:
            raise FileNotFoundError(green/split)
        jobs.extend((path,"ccpd_green",split,None,image_size) for path in paths)
    official = get_official_splits(root)
    candidates = sorted(root.rglob("ccpd_base"))
    if not candidates:
        raise FileNotFoundError("CCPD2019/ccpd_base not extracted")
    base = candidates[0]
    memberships = {}
    for split, names in official.items():
        for name in names:
            if name in memberships:
                raise ValueError("Author split lists overlap by filename")
            memberships[name] = split
    for path in sorted(base.glob("*.jpg")):
        split = memberships.get(path.name)
        if split:
            jobs.append((path,"ccpd_base",split,None,image_size))
    # Non-base official test folders are retained as a separate robustness pool.
    for directory in sorted(base.parent.iterdir()):
        if directory.is_dir() and directory.name.startswith("ccpd_") and directory != base:
            for path in sorted(directory.glob("*.jpg")):
                if path.name in official["test"]:
                    jobs.append((path,"ccpd_robustness","test",None,image_size))
    return jobs


def write_jsonl(path, records):
    with path.open("w") as file:
        for record in records:
            file.write(json.dumps(record,ensure_ascii=True,separators=(",",":"))+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("data/raw"))
    parser.add_argument("--output",type=Path,default=Path("data/manifests/mixed"))
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--minimum-train-images",type=int,default=30000)
    parser.add_argument("--height",type=int,default=512)
    parser.add_argument("--width",type=int,default=896)
    args = parser.parse_args()
    cv2.setNumThreads(0)
    args.output.mkdir(parents=True,exist_ok=True)
    jobs = build_jobs(args.root,(args.height,args.width))
    print(f"Screening {len(jobs)} source images with {args.workers} workers",flush=True)
    pools = defaultdict(list)
    rejects = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, (record,error) in enumerate(executor.map(process,jobs)):
            if error:
                rejects.append(error)
            else:
                pools[(record["source"],record["split"])].append(record)
            if (index+1)%10000 == 0:
                print(f"Screened {index+1}/{len(jobs)} images in {time.monotonic()-started:.1f}s",flush=True)
    # Preserve original split membership. Exclude training duplicates of any
    # retained held-out image, and deduplicate the training pool itself.
    heldout = {r["image_sha256"] for (source,split),records in pools.items() if split != "train" for r in records}
    seen = set()
    duplicates = []
    train = []
    for (source,split),records in sorted(pools.items()):
        if split != "train":
            continue
        for record in records:
            digest = record["image_sha256"]
            if digest in heldout or digest in seen:
                duplicates.append({"image_id":record["image_id"],"reason":"heldout_duplicate" if digest in heldout else "train_duplicate"})
            else:
                train.append(record); seen.add(digest)
    vocabulary = sorted({char for record in train for obj in record["objects"] if obj["text_valid"] for char in obj["text"]})
    Tokenizer(vocabulary).save(args.output/"vocabulary.json")
    for (source,split),records in pools.items():
        write_jsonl(args.output/f"{source}_{split}.jsonl",records)
    write_jsonl(args.output/"train.jsonl",train)
    rng = random.Random(42)
    # The project evaluation set is a declared stratified subset of official
    # source splits; full source manifests remain available for separate runs.
    selected = {}
    for split in ["val","test"]:
        records = []
        for source in ["crpd_multi","crpd_double","ccpd_base","ccpd_green","ccpd_robustness"]:
            source_records = pools.get((source,split),[])
            maximum = None if source == "crpd_multi" else 300 if source in {"crpd_double","ccpd_base","ccpd_green"} else 200
            records.extend(source_records if maximum is None or len(source_records)<=maximum else rng.sample(source_records,maximum))
        write_jsonl(args.output/f"{split}.jsonl",records)
        selected[split] = records
    preview = []
    sources = sorted({record["source"] for record in selected["val"]})
    per_source = 96 // len(sources)
    for source in sources:
        source_records = [record for record in selected["val"] if record["source"] == source]
        preview.extend(rng.sample(source_records, min(per_source, len(source_records))))
    write_jsonl(args.output/"val_preview.jsonl",preview)
    summary = {"raw_images_considered":len(jobs),"retained_train_images":len(train),
               "retained_train_plates":sum(len(r["objects"]) for r in train),
               "retained_readable_train_plates":sum(obj["text_valid"] for r in train for obj in r["objects"]),
               "training_source_counts":dict(Counter(r["source"] for r in train)),
               "source_split_counts":{f"{source}/{split}":len(records) for (source,split),records in pools.items()},
               "project_evaluation_counts":{split:dict(Counter(r["source"] for r in records)) for split,records in selected.items()},
               "rejected_images":len(rejects),"rejection_reasons":dict(Counter(r["reason"] for r in rejects)),
               "excluded_duplicate_train_images":len(duplicates),
               "corner_order_repairs":dict(Counter(r["source"] for records in pools.values() for r in records for obj in r["objects"] if obj.get("corner_order_repaired",False))),
               "ocr_mask_reasons":dict(Counter(reason for r in train for obj in r["objects"] for reason in obj["quality"]["ocr_mask_reasons"])),
               "quality_thresholds":{"minimum_contrast_std":10,"minimum_laplacian_variance":12,
                                      "maximum_extreme_pixel_fraction":0.90,"minimum_model_plate_size":[40,8],"model_image_size":[args.height,args.width]},
               "protocol":"Official source split membership retained; exact train/heldout duplicates excluded; no camera/identity independence claim.",
               "coverage":"CRPD visual spot checks found missing plates. All real full scenes use partial/target-only supervision; synthetic scenes are complete.",
               "readiness_minimum_train_images":args.minimum_train_images}
    (args.output/"quality_report.json").write_text(json.dumps(summary,indent=2)+"\n")
    write_jsonl(args.output/"rejected.jsonl",rejects)
    write_jsonl(args.output/"duplicate_exclusions.jsonl",duplicates)
    print(json.dumps(summary,indent=2),flush=True)
    if len(train)<args.minimum_train_images:
        raise RuntimeError(f"Dataset not ready: {len(train)} train images < {args.minimum_train_images}")
    manifest_digest = hashlib.file_digest((args.output/"train.jsonl").open("rb"), "sha256").hexdigest()
    (args.output/"READY.json").write_text(json.dumps({"train_images":len(train),"status":"quality_screened","coverage_certified_exhaustive":False,"report":"quality_report.json","train_manifest_sha256":manifest_digest},indent=2)+"\n")


if __name__ == "__main__":
    main()
