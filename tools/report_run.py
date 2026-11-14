"""Create aggregate English reports and plots without publishing identifying samples."""

import argparse
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,default=Path("runs/mixed_pilot"))
    parser.add_argument("--data-dir",type=Path,default=Path("data/manifests/project80"))
    parser.add_argument("--output",type=Path,default=Path("reports/mixed_pilot"))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    training=[json.loads(line) for line in (args.run_dir/"train.jsonl").read_text().splitlines()]
    reviewed=[json.loads(p.read_text()) for p in sorted(args.run_dir.glob("validation_reviewed_step_*.json"))]
    validations=reviewed or [json.loads(p.read_text()) for p in sorted(args.run_dir.glob("val_step_*.json"))]
    val=json.loads((args.run_dir/"validation_full.json").read_text())
    test=json.loads((args.run_dir/"test_full.json").read_text())
    metadata=json.loads((args.run_dir/"metadata.json").read_text())
    quality=json.loads((args.data_dir/"quality_report.json").read_text())
    config=yaml.safe_load((args.run_dir/"config.yaml").read_text())
    per_source=json.loads((args.run_dir/"per_source_metrics.json").read_text())
    inference_note = ("Enhanced inference uses predicted-region beam search and the explicit protocol recorded in validation_full.json; "
                      "its input scales and confidence scoring differ from the training image size. Threshold calibration retains the configured detection-recall floor. "
                      "Periodic baseline, single-scale, and multi-scale TensorBoard curves must not be joined.") if val.get('inference_protocol') else "Inference uses the original greedy baseline."
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    steps=[r["step"] for r in training]
    axes[0,0].plot(steps,[r["loss"] for r in training],label="Total loss")
    axes[0,0].plot(steps,[r["ocr"] for r in training],label="OCR cross entropy")
    axes[0,0].set_title("Training losses");axes[0,0].legend()
    if validations:
        vs=[r["step"] for r in validations]
        for key,label in [("ap50","AP50"),("detection_recall","Recall"),("detection_f1","F1")]:
            axes[0,1].plot(vs,[r[key] for r in validations],marker="o",label=label)
        axes[0,1].legend()
        axes[1,0].plot(vs,[r["e2e_f1"] for r in validations],marker="o",label="E2E F1")
        axes[1,0].plot(vs,[r["localized_ocr_exact_accuracy"] or 0 for r in validations],marker="o",label="Localized OCR exact accuracy")
        axes[1,0].legend()
    pool_name = "reviewed" if reviewed else "original preview"
    axes[0,1].set_title(f"Periodic {pool_name} validation: detection")
    axes[1,0].set_title(f"Periodic {pool_name} validation: recognition")
    telemetry=[r for r in training if "gpu_utilization_percent" in r]
    if telemetry:
        axes[1,1].plot([r["step"] for r in telemetry],[r["gpu_utilization_percent"] for r in telemetry],label="GPU utilization (%)")
        axes[1,1].set_ylim(0,105);axes[1,1].legend()
    axes[1,1].set_title("GPU utilization snapshots")
    for ax in axes.flat:
        ax.set_xlabel("Optimizer step");ax.grid(alpha=.25)
    fig.savefig(args.output/"training_curves.png",dpi=160)
    plt.close(fig)
    sources=list(per_source["test"])
    x=np.arange(len(sources))
    fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
    ax.bar(x-.18,[per_source["test"][s]["detection_f1"] for s in sources],width=.36,label="Detection F1")
    ax.bar(x+.18,[per_source["test"][s]["e2e_f1"] for s in sources],width=.36,label="E2E F1")
    ax.set_xticks(x,[s.replace('_',' ') for s in sources]);ax.set_ylim(0,1);ax.legend();ax.grid(axis="y",alpha=.25)
    ax.set_title("Held-out test performance by source")
    fig.savefig(args.output/"test_by_source.png",dpi=160);plt.close(fig)
    for name in ["validation_full.json","test_full.json","per_source_metrics.json","metadata.json"]:
        shutil.copyfile(args.run_dir/name,args.output/name)
    shutil.copyfile(args.data_dir/"quality_report.json",args.output/"quality_report.json")
    def percent(value):
        return "N/A" if value is None else f"{100*value:.2f}%"
    rows=[]
    for key,label in [("ap50","Detection AP50"),("ap50_95","Detection AP50:95"),("detection_precision","Detection precision"),("detection_recall","Detection recall"),("detection_f1","Detection F1"),("e2e_precision","E2E precision"),("e2e_recall","E2E recall"),("e2e_f1","E2E F1"),("localized_ocr_exact_accuracy","Localized OCR exact accuracy"),("full_scene_success_rate","Full-scene success")]:
        rows.append(f"| {label} | {percent(val[key])} | {percent(test[key])} |")
    source_rows=[f"| {s} | {m['images']} | {percent(m['ap50'])} | {percent(m['detection_recall'])} | {percent(m['e2e_f1'])} |" for s,m in per_source["test"].items()]
    stable=[r for r in training if r['step']>100]
    report=f'''# Mixed-Data Pilot Results

This report contains measured results from optimizer step {test['step']}. It is an initial pilot, not a converged or production-quality benchmark.

## Dataset and quality

- Source images screened: {quality['raw_images_considered']:,}.
- Retained training images after quality and exact-duplicate filtering: {quality['retained_train_images']:,}.
- Training plates: {quality['retained_train_plates']:,}; OCR-eligible plates: {quality['retained_readable_train_plates']:,}.
- Project validation images: {val['images']:,}; project test images: {test['images']:,}.
- Split policy: {quality.get('split_policy',quality['protocol'])}
- Original source membership remains recorded. Exact-image and plate-identity overlap across project splits is explicitly checked. Camera independence is not established.
- Project evaluation uses the documented stratified subsets of project holdouts, with all eligible CRPD-multi project holdouts included. It does not evaluate every held-out image or reproduce official source splits.
- Visual inspection found unannotated real plates. Real-scene training therefore uses positive and duplicate-only supervision; known-complete procedural compositions supply background supervision.
- Blurred cases are retained as requested. Contrast, sharpness, exposure, and resized plate dimensions are diagnostic only. Missing/placeholder transcriptions are masked for OCR, with their detection targets retained. The annotation screen does not certify every transcription as correct.

## Run

- Total parameters: {metadata['parameters']['total']:,}; pretrained ViT parameters: {metadata['parameters']['backbone']:,}.
- Hardware: {metadata['gpu']}; PyTorch {metadata['torch']}; CUDA {metadata['cuda']}.
- Physical batch size: 32; no gradient accumulation; image size: 512 by 896; BF16.
- ViT-Small/16, native detail features, 16 instance queries, six detection layers, four text layers.
- AdamW; head LR {config['learning_rate']}; backbone LR {config['backbone_learning_rate']}; first {config['freeze_backbone_steps']} steps freeze the ViT; GT-region probability reaches zero at step {config['gt_crop_steps']}.
- Formal training starts only after quality preparation creates the dataset readiness marker.
- Peak allocated CUDA memory: {max(r['gpu_peak_gib'] for r in training):.2f} GiB.
- Median steady-training throughput: {np.median([r['steps_per_second'] for r in stable])*32:.1f} images/s (excludes periodic evaluation/checkpoint time).
- Threshold {test['confidence_threshold']:.2f} was selected on full project validation and then fixed for test. No NMS is used.
- {inference_note}

## Results

| Metric | Validation | Test |
| --- | ---: | ---: |
{chr(10).join(rows)}

Localized OCR accuracy is conditional on successful localization. E2E F1 additionally penalizes missed plates, wrong strings, and extra predictions.

| Test source | Images | AP50 | Detection recall | E2E F1 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(source_rows)}

![Training curves](training_curves.png)

![Test performance by source](test_by_source.png)

## Interpretation limits

The official real-scene labels are not exhaustive. Predictions on visible but unlabeled plates can be counted as false positives. Synthetic background transfer and the short pilot budget are additional limits. These numbers must not be presented as a directly comparable official CCPD single-target benchmark or evidence of deployment readiness.

Full numeric outputs and source counts are stored beside this report. Local checkpoints, predictions, original images, and visual audit samples remain outside Git under ignored directories. The inference checkpoint is `runs/mixed_pilot/inference.pt`; TensorBoard is served on port 6006.
'''
    (args.output/"README.md").write_text(report)
    print(args.output/"README.md")


if __name__=="__main__":
    main()
