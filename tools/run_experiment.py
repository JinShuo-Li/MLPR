"""Run training and final evaluation as a durable local subprocess workflow."""

import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import traceback
import yaml


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/mixed_pilot.yaml')
    parser.add_argument('--publish-report',action='store_true')
    parser.add_argument('--resume',help='Resume an existing optimizer checkpoint to the configured total step count')
    args=parser.parse_args()
    config=yaml.safe_load(Path(args.config).read_text())
    data_dir=Path(config['data_dir']);run_dir=Path(config['run_dir'])
    ready=json.loads((data_dir/'READY.json').read_text())
    if ready['train_images']<30000:raise RuntimeError('Prepared dataset is too small')
    run_dir.mkdir(parents=True,exist_ok=True)
    state={'started_utc':datetime.now(timezone.utc).isoformat(),'config':args.config,
           'requested_steps':config['steps'],'batch_size':config['batch_size'],'train_images':ready['train_images']}
    def save(phase,**extra):
        state.update(phase=phase,updated_utc=datetime.now(timezone.utc).isoformat(),**extra)
        (run_dir/'orchestration.json').write_text(json.dumps(state,indent=2)+'\n')
    try:
        save('starting_training')
        with (run_dir/'console.log').open('a',buffering=1) as log:
            command=[sys.executable,'-u','-m','lpr.train','--config',args.config]
            if args.resume:command.extend(['--resume',args.resume])
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            save('training',training_pid=process.pid)
            code=process.wait()
        if code:raise RuntimeError(f'Training failed with exit code {code}; inspect {run_dir/"console.log"}')
        save('final_evaluation')
        subprocess.run([sys.executable,'-u','tools/finish_evaluation.py','--run-dir',str(run_dir),'--data-dir',str(data_dir)],check=True)
        save('generating_report')
        subprocess.run([sys.executable,'tools/report_run.py','--run-dir',str(run_dir),'--data-dir',str(data_dir)],check=True)
        if args.publish_report:
            save('publishing_aggregate_report')
            path='reports/mixed_pilot'
            subprocess.run(['git','add','--',path],check=True)
            changed=subprocess.run(['git','diff','--cached','--quiet','--',path]).returncode
            if changed:
                subprocess.run(['git','commit','--only',path,'-m',f"report: record measured evaluation after {config['steps']} steps"],check=True)
                subprocess.run(['git','push','origin','main'],check=True)
        save('complete')
        print('Training, held-out evaluation, and aggregate reporting completed.',flush=True)
    except BaseException as error:
        save('failed',error=str(error))
        traceback.print_exc()
        raise


if __name__=='__main__':main()
