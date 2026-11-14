"""Single-GPU training with phased regional supervision and TensorBoard logging."""

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
import yaml

from .data import PlateDataset, collate, move_targets
from .evaluate import collect_predictions, metrics, calibrate_threshold
from .losses import SetCriterion, make_denoising, recognition_loss
from .model import PlateModel
from .tokenizer import Tokenizer


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def initialize_worker(worker):
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed)
    import cv2
    cv2.setNumThreads(0)


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mixed_pilot.yaml")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--run-dir")
    parser.add_argument("--resume")
    parser.add_argument('--initialize-from', help='Load weights and vocabulary only; start a separate optimizer and step counter')
    parser.add_argument("--overfit", type=int, help="Limit training examples and disable image augmentation")
    parser.add_argument("--no-eval", action="store_true", help="Profiling only")
    parser.add_argument('--stop-after-step',type=int,help='Save and exit at this global step without changing the configured schedule endpoint')
    args = parser.parse_args()
    if args.resume and args.initialize_from:
        parser.error('--resume and --initialize-from are mutually exclusive')
    config = yaml.safe_load(Path(args.config).read_text())
    for key in ["steps", "batch_size", "run_dir"]:
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    run_dir = Path(config["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    seed_everything(config["seed"])
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    if not torch.cuda.is_available():
        raise RuntimeError("This training entry point requires CUDA")
    data_dir = Path(config["data_dir"])
    if config.get("require_ready", False):
        ready = json.loads((data_dir / "READY.json").read_text())
        if ready["train_images"] < config["minimum_train_images"]:
            raise ValueError("Quality-screened training dataset is below the required minimum")
    tokenizer = Tokenizer.load(data_dir / "vocabulary.json")
    if config.get('additional_characters'):
        tokenizer = Tokenizer(tokenizer.characters+[c for c in config['additional_characters'] if c not in tokenizer.mapping],tokenizer.max_length)
    if config['model'].get('native_roi'):
        config['model']['province_token_ids'] = [tokenizer.mapping[c] for c in tokenizer.characters if '\u4e00'<=c<='\u9fff' and c not in {'\u5b66','\u8b66'}]
        config['model']['city_o_token_id'] = tokenizer.mapping.get('O')
        (run_dir/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    resume_state = torch.load(args.resume,map_location='cpu',weights_only=False) if args.resume else None
    model = PlateModel(len(tokenizer), pretrained=not bool(args.resume or args.initialize_from), **config["model"]).to(device)
    initialization_step = 0
    if args.initialize_from:
        initialization = torch.load(args.initialize_from, map_location='cpu', weights_only=False)
        if initialization['vocabulary'] != {'characters':tokenizer.characters,'max_length':tokenizer.max_length}:
            raise ValueError('Initialization vocabulary differs from the training vocabulary')
        model.load_state_dict(initialization['model'])
        initialization_step = initialization['step']
        del initialization
    groups = {}
    for name, parameter in model.named_parameters():
        backbone = name.startswith("backbone.vit.")
        decay = parameter.ndim >= 2 and not any(x in name for x in ["embedding", "positions", "references", "queries"])
        added = resume_state is not None and name not in resume_state['model']
        groups.setdefault((backbone, decay, added), []).append(parameter)
    optimizer_groups = [
        {"params": params, "lr": config["backbone_learning_rate"] if backbone else config["learning_rate"],
         "initial_lr": config["backbone_learning_rate"] if backbone else config["learning_rate"],
         "weight_decay": config["weight_decay"] if decay else 0.0,
         **({'native_warmup_start':resume_state['step']} if added else {})}
        for (backbone, decay, added), params in groups.items()]
    names_by_id = {id(p):name for name,p in model.named_parameters()}
    for group in optimizer_groups:
        group['parameter_names'] = [names_by_id[id(p)] for p in group['params']]
    if resume_state and all('parameter_names' in g for g in resume_state['optimizer']['param_groups']):
        named = dict(model.named_parameters())
        old_names = {n for g in resume_state['optimizer']['param_groups'] for n in g['parameter_names']}
        if old_names==set(named):
            optimizer_groups = [{**{k:v for k,v in g.items() if k!='params'},
                                 'params':[named[n] for n in g['parameter_names']]}
                                for g in resume_state['optimizer']['param_groups']]
    optimizer = torch.optim.AdamW(optimizer_groups, fused=True)
    criterion = SetCriterion()
    train_data = PlateDataset(data_dir / "train.jsonl", tuple(config["image_size"]), augment=not bool(args.overfit),
                              limit=args.overfit, allow_source_coverage=config["allow_source_coverage"],
                              synthetic_probability=0.0 if args.overfit else config.get("synthetic_probability", 0.0),
                              augmentation=config.get('augmentation'),include_native=model.native_roi)
    val_manifest = Path(config['validation_manifest']) if config.get('validation_manifest') else data_dir / config.get("periodic_val_manifest", "val.jsonl")
    val_digest = hashlib.sha256(val_manifest.read_bytes()).hexdigest()
    val_tag = config.get("validation_tag", "validation")
    val_data = PlateDataset(val_manifest, tuple(config["image_size"]), limit=config["eval_limit"],include_native=model.native_roi)
    generator = torch.Generator().manual_seed(config["seed"])
    sampler = None
    if config.get("source_probabilities"):
        from collections import Counter
        source_counts = Counter(record["source"] for record in train_data.records)
        probabilities = config["source_probabilities"]
        if set(source_counts) - set(probabilities):
            raise ValueError("Training source missing from configured mixture")
        if config.get('province_sampling'):
            from .sampling import province_balanced_weights
            weights, sampling = province_balanced_weights(train_data.records, probabilities, **config['province_sampling'])
            (run_dir/'sampling.json').write_text(json.dumps(sampling,ensure_ascii=True,indent=2)+'\n')
        else:
            weights = [probabilities[record["source"]] / source_counts[record["source"]] for record in train_data.records]
        sampler = WeightedRandomSampler(weights, num_samples=len(train_data), replacement=True, generator=generator)
    loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=sampler is None, sampler=sampler, num_workers=config["workers"],
                        pin_memory=True, persistent_workers=config["workers"] > 0, collate_fn=collate,
                        worker_init_fn=initialize_worker, generator=generator, drop_last=False)
    val_loader = DataLoader(val_data, batch_size=min(config["batch_size"], 8), shuffle=False, num_workers=4,
                            pin_memory=True, persistent_workers=True, collate_fn=collate, worker_init_fn=initialize_worker)
    writer = SummaryWriter(str(run_dir / "tensorboard"))
    counts = model.parameter_counts()
    metadata = {"parameters": counts, "vocabulary_size": len(tokenizer), "gpu": torch.cuda.get_device_name(),
                "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory, "torch": torch.__version__,
                "cuda": torch.version.cuda, "train_images": len(train_data), "periodic_val_images": len(val_data),
                "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
                "coverage": config["coverage_note"], "validation_manifest_sha256": val_digest,
                "validation_tag": val_tag, "initialization": "Restored checkpoint." if args.resume else "ImageNet-pretrained ViT; detection and text heads random."}
    if args.initialize_from:
        metadata.update(initialization='Weights-only initialization; optimizer, RNG seed, and local step counter are new.',
                        initialization_checkpoint=args.initialize_from, initialization_step=initialization_step,
                        planned_additional_steps=config['steps'])
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    writer.add_text("run/metadata", json.dumps(metadata, indent=2), 0)
    step, best_score, threshold = 0, (-1., -1.), 0.5
    if args.resume:
        state = resume_state
        from .checkpoint_migration import restore_model, restore_optimizer
        migration = restore_model(model,state,tokenizer)
        if len(optimizer.param_groups)==len(state['optimizer']['param_groups']) and not migration['new_model_state_entries']:
            optimizer.load_state_dict(state['optimizer'])
        else:
            migration.update(restore_optimizer(model,optimizer,state))
        (run_dir/'checkpoint_migration.json').write_text(json.dumps(migration,indent=2)+'\n')
        step = state["step"]; threshold = state.get("threshold", 0.5)
        best_score = tuple(state.get("best_score", best_score))
        old_manifest = state.get("config", {}).get("periodic_val_manifest", "val.jsonl")
        changed_validation = old_manifest != config.get("periodic_val_manifest", "val.jsonl") or (
            state.get("validation_manifest_sha256") not in (None, val_digest))
        if changed_validation:
            best_score, threshold = (-1., -1.), 0.5
            print("Validation pool changed; reset best-score and threshold selection.", flush=True)
        if state['model_config']!=config['model']:
            best_score = (-1.,-1.)
            print('Recognition architecture changed; reset best selection while preserving step and optimizer.',flush=True)
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"]); random.setstate(state["python_rng"])
        print("Resumed optimizer/model/RNG state; data workers start a new shuffled iterator.", flush=True)
        resume_state = None
    def validate():
        previous_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('highest')
        if config.get('validation_protocol'):
            from .inference import collect_protocol_predictions
            protocol = json.loads(Path(config['validation_protocol']).read_text())
            protocol.update(batch_size=4, region_batch_size=32)
            records = collect_protocol_predictions(model, str(val_manifest), tokenizer, protocol)
        else:
            records = collect_predictions(model, val_loader, tokenizer)
        torch.set_float32_matmul_precision(previous_precision)
        if 'fixed_validation_threshold' in config:
            selected_threshold = config['fixed_validation_threshold']
        else:
            selected_threshold, _ = calibrate_threshold(records)
        values = metrics(records, selected_threshold)
        from .recognition_diagnostics import character_diagnostics
        values.update(character_diagnostics(records, selected_threshold))
        values.update({"step": step, "split": val_tag, "coverage": config["coverage_note"],
                       "manifest_sha256": val_digest})
        stem = "val" if val_tag == "validation" else val_tag
        (run_dir / f"{stem}_step_{step:06d}.json").write_text(json.dumps(values, indent=2) + "\n")
        for key, value in values.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(f"{val_tag}/{key}", value, step)
        print("VALIDATION " + json.dumps(values), flush=True)
        writer.flush()
        return selected_threshold, values

    baseline_metrics = {}
    if not args.no_eval and (args.resume or args.initialize_from) and config.get("evaluate_on_resume", False):
        threshold, baseline_metrics = validate()
        # Include the unchanged resumed model in selection on the new pool.
        baseline_score = (baseline_metrics["e2e_f1"], baseline_metrics["detection_f1"])
        if baseline_score > best_score:
            best_score = baseline_score
            state = {'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'model_config':config['model'],
                     'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                     'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
                     'image_size':config['image_size'],'vocabulary':{'characters':tokenizer.characters,'max_length':tokenizer.max_length}}
            state.update(config=config, threshold=threshold, best_score=best_score,
                         last_metrics=baseline_metrics, validation_manifest_sha256=val_digest)
            atomic_save(state, run_dir / "best.pt")
        del state
    iterator = iter(loader)
    log_path = run_dir / "train.jsonl"
    start_time = time.perf_counter()
    previous_log = start_time
    train_steps_since_log = 0
    last_metrics = baseline_metrics
    stop_step = min(config['steps'],args.stop_after_step) if args.stop_after_step is not None else config['steps']
    while step < stop_step:
        model.train()
        frozen = step < config["freeze_backbone_steps"]
        for parameter in model.backbone.vit.parameters():
            parameter.requires_grad_(not frozen)
        if frozen:
            model.backbone.vit.eval()
        try:
            images, masks, targets = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, masks, targets = next(iterator)
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        targets = move_targets(targets, device)
        warmup = min(1., (step + 1) / config["warmup_steps"])
        decay = 0.1 + 0.9 * (1 + math.cos(math.pi * step / config["steps"])) / 2
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * warmup * decay
            if 'native_warmup_start' in group:
                group['lr'] *= min(1.,max(0.,(step-group['native_warmup_start']+1)/500))
        gt_probability = max(0., 1 - step / config["gt_crop_steps"])
        text_weight = min(1., (step + 1) / config["text_ramp_steps"])
        dn = make_denoising(targets, model.num_queries, config["denoising_groups"]) if step >= config["denoising_start"] else None
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(images, masks, dn)
            if model.native_roi:
                from .native_roi import attach_native_context
                attach_native_context(outputs,targets,images.shape[-2:])
            det_loss, components, assignments = criterion(outputs, targets, dn)
            ocr_loss, text_count = recognition_loss(model, outputs, targets, assignments, tokenizer,
                                                    gt_probability=gt_probability, jitter=0.03 if step > 100 else 0,
                                                    text_settings=config.get('recognition_weighting'))
            loss = det_loss + text_weight * ocr_loss
            if 'province_aux_loss' in outputs:
                components['province_aux'] = outputs['province_aux_loss']
                components['province_aux_accuracy'] = outputs['province_aux_accuracy']
                components['native_mix'] = model.native_progress()*model.native_gate.sigmoid()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient at step {step}")
        optimizer.step()
        if model.native_roi:
            model.native_updates.add_(1)
        step += 1
        train_steps_since_log += 1
        if step == 1 or step % 20 == 0:
            torch.cuda.synchronize()
            now = time.perf_counter()
            values = {"step": step, "loss": float(loss.detach()), "ocr": float(ocr_loss.detach()),
                      **{key: float(value.detach()) for key, value in components.items()},
                      "grad_norm": float(grad_norm), "gt_probability": gt_probability,
                      "steps_per_second": train_steps_since_log / (now - previous_log),
                      "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                      "elapsed_seconds": now - start_time, "readable_instances": text_count,
                      "learning_rate": max(g["lr"] for g in optimizer.param_groups)}
            try:
                telemetry = subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,power.draw","--format=csv,noheader,nounits"],text=True,timeout=3).strip().splitlines()[0].split(",")
                values.update({"gpu_utilization_percent":float(telemetry[0]),"gpu_memory_used_gib":float(telemetry[1])/1024,"gpu_power_w":float(telemetry[2])})
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
            with log_path.open("a") as file:
                file.write(json.dumps(values) + "\n")
            for key, value in values.items():
                if key != "step":
                    writer.add_scalar(f"train/{key}", value, step)
            print(json.dumps(values), flush=True)
            writer.flush()
            previous_log = now; train_steps_since_log = 0
        evaluate_now = not args.no_eval and (step % config["eval_every"] == 0 or step in config.get("early_eval_steps",[]) or step == config["steps"])
        new_best = False
        if evaluate_now:
            threshold, last_metrics = validate()
            score = (last_metrics["e2e_f1"], last_metrics["detection_f1"])
            new_best = score > best_score
            if new_best:
                best_score = score
            previous_log = time.perf_counter(); train_steps_since_log = 0
        if step % config["checkpoint_every"] == 0 or step == stop_step or new_best:
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                     "model_config": config["model"], "image_size": config["image_size"], "config": config,
                     "vocabulary": {"characters": tokenizer.characters, "max_length": tokenizer.max_length},
                     "threshold": threshold, "best_score": best_score, "last_metrics": last_metrics,
                     "validation_manifest_sha256": val_digest,
                     "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                     "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}
            atomic_save(state, run_dir / "last.pt")
            if step % config.get('retain_checkpoint_every',config['steps']) == 0:
                atomic_save(state, run_dir / f'step_{step:06d}.pt')
            if new_best:
                atomic_save(state, run_dir / "best.pt")
    writer.close()
    print(f"Finished {step} optimizer steps. Checkpoint: {run_dir / 'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
