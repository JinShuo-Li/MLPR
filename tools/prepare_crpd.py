"""Convert the official CRPD release without certifying exhaustive coverage."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import cv2
import numpy as np
from lpr.tokenizer import Tokenizer


def prepare(root, output):
    output.mkdir(parents=True, exist_ok=True)
    stats, train_chars, split_hashes = {}, set(), {}
    for split in ["train", "val", "test"]:
        records, counts, characters = [], Counter(), Counter()
        hashes = set()
        for image_path in sorted((root / split / "images").glob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label_path = root / split / "labels" / (image_path.stem + ".txt")
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Cannot decode {image_path.name}")
            h, w = image.shape[:2]
            objects = []
            for number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines()):
                if not line.strip():
                    continue
                parts = re.split(r"[\s,]+", line.strip(), maxsplit=9)
                if len(parts) == 9:
                    parts.append("")
                    counts["missing_text_annotations"] += 1
                if len(parts) != 10:
                    raise ValueError(f"Unexpected annotation format: {label_path}:{number + 1}")
                quad = np.array([float(value) for value in parts[:8]], dtype=np.float32).reshape(4, 2)
                text = parts[9].strip()
                if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 1:
                    raise ValueError(f"Invalid quadrilateral: {label_path}:{number + 1}")
                if not np.isfinite(quad).all():
                    raise ValueError("Non-finite coordinates")
                # Out-of-image labels remain localized targets; OCR is skipped.
                inside = bool((quad >= 0).all() and (quad[:, 0] <= w).all() and (quad[:, 1] <= h).all())
                readable = inside and 5 <= len(text) <= 16 and not any(c in text for c in "?*#$@_~")
                objects.append({"instance_id": str(number), "quad": quad.tolist(), "quad_valid": True,
                                "text": text, "text_valid": readable, "type": int(parts[8])})
                characters.update(text)
                if readable and split == "train":
                    train_chars.update(text)
                counts["plates"] += 1
                counts["readable_plates"] += readable
            if len(objects) > 16:
                raise ValueError(f"Query capacity exceeded in {image_path.name}")
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            hashes.add(digest)
            record = {"schema_version": "1.0", "image_id": f"crpd_multi/{split}/{image_path.stem}",
                      "image_path": str(image_path.resolve()), "image_sha256": digest,
                      "width": w, "height": h, "source": "CRPD-multi", "split": split,
                      "coverage": "source_declared", "background_supervision": False,
                      "coverage_note": "Author multi-plate annotations; not individually certified exhaustive.",
                      "objects": objects, "ignore_polygons": []}
            records.append(record)
            counts[f"images_with_{len(objects)}_plates"] += 1
        (output / f"{split}.jsonl").write_text("".join(json.dumps(record, ensure_ascii=True) + "\n" for record in records))
        stats[split] = {"images": len(records), **dict(counts), "characters": dict(characters)}
        split_hashes[split] = hashes
    overlaps = {f"{a}_{b}": len(split_hashes[a] & split_hashes[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
    if any(overlaps.values()):
        raise ValueError(f"Cross-split identical images found: {overlaps}")
    Tokenizer(sorted(train_chars)).save(output / "vocabulary.json")
    stats["cross_split_exact_image_duplicates"] = overlaps
    stats["coverage_status"] = "Source-declared annotations; no exhaustive per-image audit."
    stats["protocol"] = "Official release splits; no claim of vehicle/camera independence."
    (output / "conversion_report.json").write_text(json.dumps(stats, ensure_ascii=True, indent=2) + "\n")
    print(json.dumps({split: {k: v for k, v in values.items() if k != "characters"} if isinstance(values, dict) else values for split, values in stats.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/raw/CRPD_multi"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests/crpd_multi"))
    args = parser.parse_args()
    prepare(args.root, args.output)
