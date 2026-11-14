"""Freeze aggregate paper evidence; never export identifying annotations or examples."""

from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'paper'


def main():
    sources={}
    def read(relative):
        path=ROOT/relative
        sources[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    baseline=read(Path('reports/independent_validation_v1/baseline_step20000.json'))['val_core']['0.8']
    stats=read(Path('reports/independent_validation_v1/statistics.json'))
    freeze=read(Path('reports/independent_validation_v1/freeze_receipt.json'))
    run=ROOT/'runs/augmentation_80k'
    historical=[read(p.relative_to(ROOT)) for p in sorted(run.glob('independent_core_step_*.json'))]
    native=[read(p.relative_to(ROOT)) for p in sorted(run.glob('independent_core_native_roi_step_*.json'))]
    if not native:
        raise ValueError('A measured native checkpoint is required for the paper snapshot')
    diagnosis=read(Path('data/audits/model_improvement_step002000/analysis.json'))
    geometry=read(Path('data/audits/quad_capacity_analysis.json'))
    metadata=read(Path('runs/augmentation_80k/metadata.json'))
    train=json.loads((run/'train.jsonl').read_text().splitlines()[-1])
    snapshot={'captured_utc':datetime.now(timezone.utc).isoformat(),
              'source_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'source_file_sha256':sources,'baseline_core':baseline,'historical_phase':historical,
              'native_phase':native,'latest_training':train,'model_metadata':metadata,
              'frozen_dataset':stats,'freeze_receipt':freeze,
              'error_diagnostic':{k:diagnosis[k] for k in ['checkpoint_step','error_counts','by_plate_height','scope']},
              'corner_capacity_diagnostic':geometry,
              'status':'Interim working draft; native continuation endpoint 80000 is not complete; no comparison or ablation results supplied'}
    out=PAPER/'evidence';out.mkdir(exist_ok=True)
    (out/'snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=True,indent=2)+'\n')
    latest=native[-1]
    macros={'LatestNativeStep':str(latest['step']),'LatestNativeFone':f"{latest['e2e_f1']*100:.2f}",
            'LatestNativeScene':f"{latest['full_scene_success_rate']*100:.2f}",
            'SnapshotTrainStep':str(train['step'])}
    (out/'numbers.tex').write_text('% Generated from the frozen aggregate snapshot.\n'+''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in macros.items()))
    lines=['\\begin{table}[t]','\\centering\\small',r'\begin{tabular}{lrrr}',r'\toprule',
           r'Run / phase step & Det. R & E2E F1 & Scene \\',r'\midrule']
    rows=[('Preserved baseline',baseline)]
    rows += [(f'Augmented / {r["step"]:,}',r) for r in historical if r['step'] in {0,1000,2000,3000,4000}]
    rows += [(f'Native / {latest["step"]:,}',latest)]
    for label,row in rows:
        lines.append(label+' & '+' & '.join(f"{row[k]*100:.2f}" for k in ['detection_recall','e2e_f1','full_scene_success_rate'])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Measured strict-core development snapshots (percent). Det. R: detection recall; Scene: complete-scene success. Preserved baseline and phase-zero executions differ. All rows are the same project lineage, not cross-model comparisons or controlled ablations.}',r'\label{tab:trajectory}',r'\end{table}']
    (out/'results_table.tex').write_text('\n'.join(lines)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(3.3,1.9),layout='constrained')
    for metric,label,color in [('e2e_f1','E2E F1','#176b8c'),('full_scene_success_rate','Complete scenes','#af5a31')]:
        all_rows=historical+native
        ax.plot([r['step'] for r in all_rows],[r[metric]*100 for r in all_rows],'-o',ms=2,lw=1,color=color,label=label)
    ax.axvline(4000,color='#777777',ls='--',lw=.7)
    ax.set(xlabel='Augmentation-phase optimizer step',ylabel='Strict-core score (%)')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,fontsize=7,loc='lower right')
    fig.savefig(PAPER/'figures/trajectory.pdf');plt.close(fig)
    print('Frozen paper evidence at native validation step',latest['step'],'and observed training step',train['step'])


if __name__=='__main__':
    main()
