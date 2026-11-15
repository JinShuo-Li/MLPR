"""Generate additional aggregate tables from the frozen manuscript evidence."""
import json
from pathlib import Path

paper=Path(__file__).resolve().parents[1]
snapshot=json.loads((paper/'evidence/snapshot.json').read_text())
root=paper.parent
base=snapshot['id_evaluation']['metrics']['by_source']
others={k:json.loads((root/'reports/id_baselines_v1'/f'{k}.json').read_text())['metrics']['by_source'] for k in ['hyperlpr3_high','yolov5_plate','yolov8_plate']}
lines=[r'\begin{table}[t]',r'\centering',r'\setlength{\tabcolsep}{2pt}',r'\begin{tabular}{lrrrrr}',r'\toprule',r'Source & $n$ & MLPR & Hyper & V5 & V8 \\',r'\midrule']
for key,label in [('ccpd_base','Base'),('ccpd_robustness','Difficult'),('ccpd_green','Green'),('crpd_double','CRPD double'),('crpd_multi','CRPD multi')]:
 vals=[base[key]['e2e_f1']]+[v[key]['e2e_f1'] for v in others.values()]
 lines.append(f"{label} & {base[key]['images']} & "+' & '.join(f'{x*100:.2f}' for x in vals)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Per-source E2E F1 on frozen ID-1000. Hyper denotes HyperLPR3 high; V5/V8 denote the official YOLO plate pipelines. Small CRPD groups limit ranking precision.}',r'\end{table}']
lines += [r'\begin{table}[t]',r'\centering',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lrrr}',r'\toprule',r'Configuration & Base & Difficult & Green \\',r'\midrule']
for key,label in [('full','Complete'),('single_scale_512','512 scale'),('greedy','Greedy'),('no_province_bias','Province bias off'),('no_native_fusion','Native fusion off')]:
 d=snapshot['ablations']['results'][key]['by_source']
 lines.append(label+' & '+' & '.join(f"{d[s]['e2e_f1']*100:.2f}" for s in ['ccpd_base','ccpd_robustness','ccpd_green'])+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Component analysis by the three larger source groups (E2E F1, percent). Every row uses identical checkpoint weights and threshold.}',r'\end{table}']
(paper/'evidence/supplement_tables.tex').write_text('\n'.join(lines)+'\n')
