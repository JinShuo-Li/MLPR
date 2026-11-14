"""Calibrate on full project validation, evaluate test once, and export a checkpoint."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import torch
from torch.utils.tensorboard import SummaryWriter


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,default=Path("runs/mixed_pilot"))
    parser.add_argument("--data-dir",type=Path,default=Path("data/manifests/project80"))
    parser.add_argument("--checkpoint",default="last.pt")
    args=parser.parse_args()
    checkpoint=args.run_dir/args.checkpoint
    protocol_path = args.run_dir / 'inference_protocol.json'
    protocol_args = ['--protocol', str(protocol_path)] if protocol_path.exists() else []
    subprocess.run([sys.executable,"-u","-m","lpr.evaluate","--checkpoint",str(checkpoint),"--manifest",str(args.data_dir/"val.jsonl"),"--output",str(args.run_dir/"validation_full.json"),"--calibrate", *protocol_args],check=True)
    validation=json.loads((args.run_dir/"validation_full.json").read_text())
    threshold=validation["confidence_threshold"]
    subprocess.run([sys.executable,"-u","-m","lpr.evaluate","--checkpoint",str(checkpoint),"--manifest",str(args.data_dir/"test.jsonl"),"--output",str(args.run_dir/"test_full.json"),"--threshold",str(threshold), *protocol_args],check=True)
    test=json.loads((args.run_dir/"test_full.json").read_text())
    from lpr.evaluate import metrics
    per_source={}
    for split,filename in [("validation","validation_full"),("test","test_full")]:
        records=json.loads((args.run_dir/f"{filename}.predictions.json").read_text())
        per_source[split]={}
        for source in sorted({r["image_id"].split('/')[0] for r in records}):
            per_source[split][source]=metrics([r for r in records if r["image_id"].split('/')[0]==source],threshold)
    (args.run_dir/"per_source_metrics.json").write_text(json.dumps(per_source,indent=2)+"\n")
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    export={key:state[key] for key in ["model","step","model_config","image_size","config","vocabulary"]}
    export["threshold"]=threshold
    export['inference_protocol'] = json.loads(protocol_path.read_text()) if protocol_path.exists() else None
    if export['inference_protocol']:
        export['inference_protocol']['threshold'] = threshold
    export["validation_metrics"]=validation
    export["test_metrics"]=test
    torch.save(export,args.run_dir/"inference.pt")
    writer=SummaryWriter(str(args.run_dir/"tensorboard"))
    for split,values in [("validation_full",validation),("test_full",test)]:
        for key,value in values.items():
            if isinstance(value,(int,float)):
                writer.add_scalar(f"{split}/{key}",value,state["step"])
        writer.add_histogram(f"{split}/matched_query_usage",torch.tensor(values["matched_query_usage"]),state["step"])
    writer.close()
    (args.run_dir/"EVALUATED.json").write_text(json.dumps({"status":"complete","step":state["step"],"threshold":threshold,"inference_checkpoint":"inference.pt"},indent=2)+"\n")
    print(f"Evaluation complete at step {state['step']}; exported {args.run_dir/'inference.pt'}",flush=True)


if __name__=="__main__":
    main()
