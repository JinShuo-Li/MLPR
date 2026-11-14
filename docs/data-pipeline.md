# Data Pipeline

## Coverage and readability are separate

Three distinct properties must be represented:

1. Object coverage: are all in-scope plate instances in the annotated region labeled?
2. Localization validity: are box/corner targets reliable for a particular instance?
3. Transcription validity: which characters, if any, are readable and labeled?

A plate can be unreadable but fully localized. A crop can have valid OCR while its original full image is unsuitable for background supervision.

Use coverage values `complete`, `partial`, and `unknown`, together with audit provenance. “Complete” always refers to a written scope, such as visible plates above a defined size threshold. Objects outside that scope need an explicit ignore policy.

## Canonical manifest

Use versioned JSONL or Parquet manifests with immutable image references and checksums. An illustrative record with English placeholders:

```json
{
  "schema_version": "1.0",
  "image_id": "source_sequence_frame_0001",
  "image_path": "images/frame_0001.jpg",
  "image_sha256": "<sha256>",
  "width": 1920,
  "height": 1080,
  "source": "example",
  "source_release": "release-id",
  "split": "train",
  "camera_id": "camera-01",
  "sequence_id": "sequence-01",
  "capture_time": null,
  "coverage": "complete",
  "coverage_scope": "visible in-scope plates under annotation policy v1",
  "coverage_audit_id": "audit-001",
  "background_supervision": true,
  "objects": [
    {
      "instance_id": "plate-01",
      "bbox_xyxy": [100, 200, 260, 250],
      "quad": [[100, 200], [260, 200], [260, 250], [100, 250]],
      "quad_valid": true,
      "text": "PLATE_TEXT",
      "text_valid": true,
      "character_valid_mask": null,
      "legibility": "readable",
      "layout": "single_line",
      "plate_type": "unknown",
      "occluded": false,
      "truncated": false,
      "ignore_detection": false
    }
  ],
  "ignore_polygons": []
}
```

The placeholder transcription is not an actual plate sample. Production transcriptions use the domain vocabulary, including native characters when necessary, with English keys and documentation.

Require fields rather than guessing missing IDs or coverage. Keep the original annotation record or a reference to it so conversions are auditable.

## Ingestion stages

```text
Official data release
    -> source adapter and source hashes
    -> canonical annotations
    -> structural and visual QA
    -> coverage / legibility audit
    -> split and leakage checks
    -> versioned immutable manifests
    -> image decode and transforms
    -> target and text collation
    -> model batch
```

Source adapters must decode filename labels, character indices, encodings, corner conventions, and unreadable markers exactly as documented for that release. Do not assume that a province index, Unicode string, or unknown marker has the same meaning across datasets.

Normalize Unicode consistently, preserve meaningful symbols, and retain original text. Do not map ambiguous characters to visually similar alternatives without a domain policy. Unsupported training symbols must be counted and resolved, not silently converted to PAD.

## Validation checks

- Images decode and match dimensions and checksums.
- Instance IDs are unique within images; zero-object records are explicit.
- Boxes have positive area; corners form a valid non-self-intersecting polygon with verified orientation.
- Coordinates and clipping policy are consistent, including partially visible objects.
- Bboxes enclose their associated quads under the declared tolerance.
- Text length and character validity masks agree.
- Unreadable placeholder markers are distinguished from actual symbols.
- Near-duplicate images and adjacent video frames do not cross controlled splits.
- GT counts fit capacity or trigger the overflow policy.
- Class/type mappings are source-specific and versioned.

Use rendered overlays to catch semantically incorrect corner ordering that passes numeric validation.

## Split policy

Preserve official splits for comparable benchmark reporting. Inspect them for repeated plates, sequences, and near duplicates rather than assuming independence.

Add a clearly named strict generalization split grouped by camera/sequence and, where practical, vehicle identity or normalized plate identity. For scenes containing several vehicles, group connected images sharing any identity; simply assigning each plate independently can leak other plates in the same image. Never overwrite official results with the stricter protocol.

Generate training/validation/test manifests before fitting vocabulary statistics, augmentation distributions, or synthetic sampling. Near-duplicate deduplication and identity grouping need documented thresholds.

## Background supervision

Baseline full-scene training uses only audited complete images. Partial/unknown full images can supply trusted OCR crops; they are excluded from full-scene no-object training initially. Positive-only full-scene learning is a future method requiring its own criterion, not a flag added to the standard loss.

For complete-scope images with explicit ignore regions:

1. Match eligible positive GT first.
2. Apply no-object loss to remaining queries unless their predicted region overlaps an ignore region under a documented rule.
3. Start with intersection over prediction area above 0.5 as an ignore heuristic, then inspect sensitivity.
4. Match real positives before ignore masking so a nearby unreadable-but-localized plate is not accidentally removed.

An ignore rule cannot repair unknown missing annotations with no known locations. Exclude such images from background training.

## Readability and token masks

Unidentifiable text does not remove detection targets. If character count and partial transcription alignment are reliable, mask unknown character positions in OCR loss. If length or alignment is unknown, skip sequence loss for that instance instead of pretending a partial string is complete.

An autoregressive target with unknown characters also needs an explicit decoder-input policy. The initial baseline skips partially unreadable sequences; a later masked-token experiment can use an unknown input token and score only known positions. Never replace unknown characters with PAD in the middle of an otherwise readable sequence.

## Runtime dataset and collation

Decode to RGB, apply consistent image/geometry transforms, preserve the original-to-model transform, and only then normalize coordinates to model image dimensions. Carry valid-image masks through letterboxing and all attention paths.

Return padded images, pixel masks, a list of variable-length instance targets, packed text targets/masks, geometry-valid masks, metadata, and transform records. Keep targets attached to instance IDs across filtering; do not independently sort text and boxes.

Use a deterministic worker seeding scheme and distributed sampler. Start with regular files and manifest-backed loading; add caching, WebDataset, or similar sharding only after I/O profiling. Avoid a cache that stores random augmentations as if they were raw images.

## Multi-plate synthesis

Compose plates or vehicle regions only from the training split and on audited backgrounds. Transform corners and boxes together, preserve correct reading order, and model realistic scale, occlusion, blur, compression, and illumination. If pasted content covers another target, update its visibility and OCR validity.

Track synthetic provenance and group all derivatives with their source during splitting. Test on real multi-plate scenes; strong performance on synthetic collages does not establish real crowded-scene performance.

## Proposed directory layout

```text
data/
  raw/                 # Immutable source releases, not committed
  manifests/           # Versioned sample records
  audits/              # Coverage and conversion reports
  splits/              # Official and strict split manifests
  derived/             # Rebuildable crops and caches
src/
  data/adapters/
  data/transforms/
  data/collate.py
  models/
  losses/
  evaluation/
tools/
  convert_dataset.py
  audit_annotations.py
  render_overlays.py
  check_split_leakage.py
```

These are planned modules, not existing executable commands.
