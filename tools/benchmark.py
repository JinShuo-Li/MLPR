"""Measure complete training-step throughput using a throwaway model."""

import argparse
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from lpr.data import PlateDataset,collate,move_targets
from lpr.losses import SetCriterion,make_denoising,recognition_loss
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--steps",type=int,default=15)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--data-dir",type=Path,default=Path("data/manifests/crpd_multi"))
    p.add_argument("--output",type=Path,default=Path("runs/benchmark32.json"))
    args=p.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(42);random.seed(42);np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.benchmark=True
    config=yaml.safe_load(Path('configs/mixed_pilot.yaml').read_text())
    tokenizer=Tokenizer.load(args.data_dir/'vocabulary.json')
    model=PlateModel(len(tokenizer),pretrained=False,**config['model']).cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,fused=True)
    criterion=SetCriterion()
    dataset=PlateDataset(args.data_dir/'train.jsonl',tuple(config['image_size']),synthetic_probability=.5)
    loader=DataLoader(dataset,batch_size=args.batch_size,collate_fn=collate,shuffle=True,num_workers=4,pin_memory=True)
    images,masks,targets=next(iter(loader))
    images,masks=images.cuda(),masks.cuda()
    targets=move_targets(targets,'cuda')
    # Reusing a batch isolates model/optimizer speed from the concurrent disk
    # extraction/quality-screening workload. This is explicitly not end-to-end I/O throughput.
    elapsed=[]
    gpu_elapsed=[]
    torch.cuda.reset_peak_memory_stats()
    start_event,end_event=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    for step in range(args.warmup+args.steps):
        torch.cuda.synchronize();started=time.perf_counter();start_event.record()
        optimizer.zero_grad(set_to_none=True)
        dn=make_denoising(targets,model.num_queries,groups=2)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs=model(images,masks,dn)
            detection,_,pairs=criterion(outputs,targets,dn)
            ocr,count=recognition_loss(model,outputs,targets,pairs,tokenizer,gt_probability=.5,jitter=.03)
            loss=detection+ocr
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(grad):
            raise FloatingPointError('Non-finite benchmark step')
        optimizer.step();end_event.record();torch.cuda.synchronize()
        wall=time.perf_counter()-started
        if step>=args.warmup:
            elapsed.append(wall);gpu_elapsed.append(start_event.elapsed_time(end_event)/1000)
        print(json.dumps({'step':step+1,'warmup':step<args.warmup,'seconds':round(wall,4),'loss':float(loss.detach())}),flush=True)
    telemetry=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0].split(',')
    result={'batch_size':args.batch_size,'image_size':config['image_size'],'precision':'BF16',
            'all_parameters_trainable':True,'parameters':model.parameter_counts(),'steps_measured':args.steps,'warmup_steps':args.warmup,
            'median_step_seconds':statistics.median(elapsed),'mean_step_seconds':statistics.mean(elapsed),
            'median_images_per_second':args.batch_size/statistics.median(elapsed),'median_cuda_event_seconds':statistics.median(gpu_elapsed),
            'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
            'gpu_utilization_snapshot_percent':float(telemetry[0]),'device_memory_snapshot_gib':float(telemetry[1])/1024,
            'power_snapshot_w':float(telemetry[2]),'readable_plate_instances_in_batch':count,
            'gpu':torch.cuda.get_device_name(),'scope':'Throwaway model; resident batch; full detection, denoising, OCR, backward, clipping and AdamW update. Excludes data loading, validation, and checkpoint time.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
