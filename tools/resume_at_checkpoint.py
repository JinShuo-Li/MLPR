"""Replace this experiment's process group after the next atomic checkpoint save."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/mixed_pilot.yaml')
    parser.add_argument('--controller-pid', type=int, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    run = Path(config['run_dir'])
    checkpoint = run / 'last.pt'
    initial_mtime = checkpoint.stat().st_mtime_ns
    command = Path(f'/proc/{args.controller_pid}/cmdline').read_bytes()
    if b'tools/run_experiment.py' not in command:
        raise RuntimeError('Controller is not the expected experiment process')
    group = os.getpgid(args.controller_pid)
    if group != args.controller_pid or group == os.getpgrp():
        raise RuntimeError('Experiment must have a separate process group')
    manifest = Path(config['data_dir']) / config['periodic_val_manifest']
    assert manifest.is_file()
    print('Waiting for the next atomically replaced last.pt.', flush=True)
    while checkpoint.stat().st_mtime_ns == initial_mtime:
        if not Path(f'/proc/{args.controller_pid}').exists():
            raise RuntimeError('Experiment exited before the next checkpoint')
        time.sleep(.05)
    # Freeze immediately after last.pt has been renamed into place. A concurrent
    # best.tmp can be abandoned safely; last.pt already contains all optimizer state.
    os.killpg(group, signal.SIGSTOP)
    try:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        step = state['step']
        assert state['optimizer'] and state['model']
        archive = run / f'validation_transition_step_{step:06d}'
        archive.mkdir(exist_ok=False)
        for name in ['best.pt', 'metadata.json', 'config.yaml']:
            path = run / name
            if path.exists():
                if name == 'best.pt':
                    path.rename(archive / name)
                else:
                    (archive / name).write_bytes(path.read_bytes())
    except BaseException:
        os.killpg(group, signal.SIGCONT)
        raise
    os.killpg(group, signal.SIGTERM)
    os.killpg(group, signal.SIGCONT)
    del state
    for _ in range(300):
        alive = False
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            try:
                fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
                alive |= int(fields[2]) == group and fields[0] != 'Z'
            except (FileNotFoundError, ProcessLookupError):
                pass
        if not alive:
            break
        time.sleep(.1)
    else:
        raise RuntimeError('Previous process group did not terminate')
    for name in ['last.tmp', 'best.tmp']:
        (run / name).unlink(missing_ok=True)
    with Path('/tmp/lpr-experiment.log').open('a') as log:
        process = subprocess.Popen(
            [sys.executable, '-u', 'tools/run_experiment.py', '--config', args.config,
             '--publish-report', '--resume', str(checkpoint)],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    Path('/tmp/lpr-experiment.pid').write_text(str(process.pid))
    transition = {'checkpoint_step': step, 'previous_controller_pid': args.controller_pid,
                  'new_controller_pid': process.pid, 'validation_manifest': str(manifest),
                  'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                  'restored': 'model, optimizer, step, and RNG; new shuffled worker iterator'}
    (archive / 'transition.json').write_text(json.dumps(transition, indent=2) + '\n')
    print(json.dumps(transition), flush=True)


if __name__ == '__main__':
    main()
