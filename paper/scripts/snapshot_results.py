"""Freeze aggregate manuscript evidence and render the observed training trace."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import configure, WIDTH

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT/'paper'
configure()


def render_training_figure(snapshot):
    foundation=snapshot['training_trace']['foundation']
    continuation=snapshot['training_trace']['continuation']
    historical=snapshot['historical_phase']
    native=snapshot['native_phase']
    train=snapshot['latest_training']
    fig,axes=plt.subplots(1,2,figsize=(WIDTH,2.45))
    fig.subplots_adjust(left=.085,right=.97,bottom=.23,top=.88,wspace=.38)
    ax=axes[0]
    all_rows=sorted(historical+native,key=lambda r:r['step'])
    for metric,label,color in [('e2e_f1','E2E F1','#00796b'),('full_scene_success_rate','Scene success','#d55e00')]:
        ax.plot([(r['step']+20000)/1000 for r in all_rows],[r[metric]*100 for r in all_rows],'-o',markersize=2,lw=1,color=color,label=label)
    ax.axvline(24,color='#777777',ls='--',lw=.8)
    ax.set(xlabel='Cumulative updates (k)',ylabel='Reviewed-core score (%)',title='(a) Observed validation',ylim=(50,100))
    ax.legend(frameon=False,loc='lower right',handlelength=1.1,labelspacing=.2)
    ax=axes[1]
    for rows,offset,color,label in [(foundation,0,'#0072b2','Foundation'),(continuation,20000,'#00796b','Continuation')]:
        x=np.array([r['step']+offset for r in rows])/1000;y=np.array([r['loss'] for r in rows])
        ax.plot(x,y,color=color,alpha=.15,lw=.4)
        median=[np.median(y[max(0,i-10):i+1]) for i in range(len(y))]
        ax.plot(x,median,color=color,lw=1,label=label)
    last=(20000+train['step'])/1000
    ax.axvspan(last,100,color='#eeeeee',zorder=0)
    ax.text((last+100)/2,.25,'Unobserved',transform=ax.get_xaxis_transform(),ha='center')
    ax.set(xlabel='Cumulative updates (k)',ylabel='Training objective (log)',title='(b) Staged 100k schedule',xlim=(0,100),yscale='log')
    ax.set_yticks([.3,1,3,10]);ax.set_yticklabels(['0.3','1','3','10'])
    ax.legend(frameon=False,loc='upper right',handlelength=1.1,labelspacing=.2)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
    fig.savefig(PAPER/'figures/trajectory.pdf');plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--render-frozen',action='store_true',help='Render only the committed training evidence.')
    parser.add_argument('--ablation-dir', type=Path)
    args = parser.parse_args()
    if args.render_frozen:
        render_training_figure(json.loads((PAPER/'evidence/snapshot.json').read_text()))
        return
    sources = {}
    log_prefixes = {}
    def read(relative):
        path = ROOT/relative
        raw = path.read_bytes()
        sources[str(relative)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    def trace(relative):
        raw = (ROOT/relative).read_bytes()
        raw = raw[:raw.rfind(b'\n')+1]
        sources[str(relative)] = hashlib.sha256(raw).hexdigest()
        log_prefixes[str(relative)] = {'bytes':len(raw),'sha256':sources[str(relative)]}
        rows = [json.loads(x) for x in raw.splitlines()]
        latest = {r['step']: r for r in rows}
        return [latest[k] for k in sorted(latest)]
    run = Path('runs/augmentation_80k')
    native = [read(p.relative_to(ROOT)) for p in sorted((ROOT/run).glob('independent_core_native_roi_step_*.json'))]
    historical = [read(p.relative_to(ROOT)) for p in sorted((ROOT/run).glob('independent_core_step_*.json'))]
    foundation = trace(Path('runs/mixed_pilot/train.jsonl'))
    continuation = trace(run/'train.jsonl')
    latest, train = native[-1], continuation[-1]
    baseline = read(Path('reports/independent_validation_v1/baseline_step20000.json'))['val_core']['0.8']
    ablation_dir = args.ablation_dir or sorted((ROOT/'data/audits').glob('paper_ablations_step033000_*'))[-1]
    if not (ablation_dir/'COMPLETE.json').exists():
        raise ValueError('All component evaluations must finish before publishing the manuscript snapshot.')
    ablations = read((ablation_dir/'results.json').relative_to(ROOT))
    diagnosis = read(Path('data/audits/model_improvement_step002000/analysis.json'))
    geometry = read(Path('data/audits/quad_capacity_analysis.json'))
    for relative in ['tools/evaluate_paper_ablations.py','src/lpr/model.py','src/lpr/native_roi.py','src/lpr/inference.py','paper/scripts/snapshot_results.py','paper/scripts/build_figures.py','paper/scripts/figure_style.py']:
        sources[relative] = hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
    snapshot = {'captured_utc': datetime.now(timezone.utc).isoformat(),
        'source_revision': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'source_file_sha256': sources, 'training_log_prefix_receipts': log_prefixes,
        'source_worktree_dirty': bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT)),
        'error_diagnostic': {k:diagnosis[k] for k in ['checkpoint_step','error_counts','by_plate_height','scope']},
        'corner_capacity_diagnostic':geometry, 'baseline_core': baseline, 'historical_phase': historical,
        'native_phase': native, 'latest_training': train,
        'training_trace': {name:[{k:r[k] for k in ['step','loss','ocr','learning_rate'] if k in r} for r in rows]
                           for name, rows in [('foundation',foundation),('continuation',continuation)]},
        'frozen_dataset':read(Path('reports/independent_validation_v1/statistics.json')),
        'freeze_receipt':read(Path('reports/independent_validation_v1/freeze_receipt.json')),
        'id_evaluation':read(Path('reports/id_sample_step33000/results.json')),
        'ood_crop_evaluation':read(Path('reports/external_stage_sample_step33000/results.json')),
        'pretrained_baselines':read(Path('reports/id_baselines_v1/summary.json')),
        'ablations':ablations,
        'status':'Measured interim weights and observed trace; 100000 cumulative-update final endpoint pending.',
        'counter_policy':{'foundation_updates':20000,'continuation_updates':80000,'total_schedule':100000,
                          'reported_fixed_checkpoint_cumulative_update':53000,
                          'latest_observed_cumulative_update':20000+train['step']}}
    out = PAPER/'evidence'
    (out/'snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=True,indent=2)+'\n')
    macros={'LatestNativeStep':str(latest['step']),'LatestNativeFone':f"{latest['e2e_f1']*100:.2f}",
            'LatestNativeScene':f"{latest['full_scene_success_rate']*100:.2f}",
            'SnapshotTrainStep':str(train['step']),'SnapshotCumulativeStep':f"{train['step']+20000:,}",
            'LatestCumulativeEvalStep':f"{latest['step']+20000:,}"}
    (out/'numbers.tex').write_text('% Generated from measured evidence.\n'+''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in macros.items()))
    lines=[r'\begin{table}[t]',r'\centering',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lrrr}',r'\toprule',r'Cumulative update & Det. R & E2E F1 & Scene \\',r'\midrule']
    chosen=[('20k foundation',baseline)]
    chosen += [(f"{(20000+r['step'])/1000:g}k augmentation",r) for r in historical if r['step'] in {2000,4000}]
    chosen += [(f"{(20000+latest['step'])/1000:g}k current",latest)]
    for label,row in chosen:
        lines.append(label+' & '+' & '.join(f'{row[k]*100:.2f}' for k in ['detection_recall','e2e_f1','full_scene_success_rate'])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Reviewed-core development snapshots (percent). The same continuing lineage is measured at different updates; rows are not component ablations.}',r'\label{tab:trajectory}',r'\end{table}']
    (out/'results_table.tex').write_text('\n'.join(lines)+'\n')
    names={'full':'Complete model','single_scale_512':'512 scale only','greedy':'Greedy decoder','no_province_bias':'Without province bias','no_native_fusion':'Without native fusion'}
    lines=[r'\begin{table}[t]',r'\centering',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lrrr}',r'\toprule',r'Configuration & E2E F1 & Scene & OCR \\',r'\midrule']
    for key in names:
        r=ablations['results'][key]
        lines.append(names[key]+' & '+' & '.join(f'{r[k]*100:.2f}' for k in ['e2e_f1','full_scene_success_rate','localized_ocr_exact_accuracy'])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Component analysis on the same frozen ID-1000 images and 53k checkpoint. The threshold remains 0.8. OCR is conditional on localization; Scene requires no extra outputs.}',r'\label{tab:ablations}',r'\end{table}']
    (out/'ablations_table.tex').write_text('\n'.join(lines)+'\n')
    values=ablations['results']
    delta={key:(values['full']['e2e_f1']-values[key]['e2e_f1'])*100 for key in names if key!='full'}
    (out/'ablation_numbers.tex').write_text(''.join('\\newcommand{\\'+name+'}{'+f'{delta[key]:.2f}'+'}\n' for name,key in [('ScaleDelta','single_scale_512'),('GreedyDelta','greedy'),('ProvinceDelta','no_province_bias'),('NativeDelta','no_native_fusion')]))
    render_training_figure(snapshot)
    print('Observed cumulative training:',20000+train['step'],'latest core evaluation:',20000+latest['step'])


if __name__=='__main__':
    main()
