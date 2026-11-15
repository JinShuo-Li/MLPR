"""Render measured comparisons and authorized selected qualitative paper figures."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import configure, WIDTH

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / 'paper'
FIG = PAPER / 'figures'
configure()
COLORS = {'MLPR': '#00796b', 'HyperLPR3': '#d55e00', 'YOLOv5': '#0072b2', 'YOLOv8': '#9b59b6'}
RUNS = {'MLPR': 'id_sample_1000_seed20261115_step033000_20261115_025238',
        'HyperLPR3': 'hyperlpr3_high_id_test_1000_v1_20261115_032823',
        'YOLOv5': 'yolov5_plate_id_test_1000_v1_20261115_032956',
        'YOLOv8': 'yolov8_plate_id_test_1000_v1_20261115_032824'}


def read_predictions():
    return {name: {r['image_id']: r for r in json.loads((ROOT/'data/audits'/run/'predictions.json').read_text())}
            for name, run in RUNS.items()}


def pixel_box(pred, row):
    w, h = row['width'], row['height']
    r = min(512/h, 896/w)
    factors = np.array([896*w/round(w*r), 512*h/round(h*r)])
    cx, cy, bw, bh = pred['box']
    return np.array([cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2]) * np.tile(factors, 2)


def context_patch(row, pred, width_ratio=3.3):
    image = Image.open(row['image_path']).convert('RGB')
    q = np.asarray(row['objects'][0]['quad'])
    a, b = q.min(0), q.max(0)
    center = (a+b)/2
    size = b-a
    crop_w = min(image.width, max(size[0]*1.65, size[1]*width_ratio*1.8))
    crop_h = crop_w/width_ratio
    x1 = max(0, min(image.width-crop_w, center[0]-crop_w/2))
    y1 = max(0, min(image.height-crop_h, center[1]-crop_h/2))
    crop = image.crop((int(x1), int(y1), int(x1+crop_w), int(y1+crop_h)))
    return crop, np.array([int(x1), int(y1)]), pixel_box(pred, row)


def teaser():
    rows = json.loads((ROOT/'data/audits/paper_teaser_candidates/selected.json').read_text())
    predictions = read_predictions()
    data = {'MLPR': json.loads((ROOT/'reports/id_sample_step33000/results.json').read_text())['metrics']}
    for name, filename in [('HyperLPR3','hyperlpr3_high'),('YOLOv5','yolov5_plate'),('YOLOv8','yolov8_plate')]:
        data[name] = json.loads((ROOT/'reports/id_baselines_v1'/f'{filename}.json').read_text())['metrics']
    fig = plt.figure(figsize=(WIDTH, 3.20))
    labels = ['(a) Oblique view', '(b) Motion blur', '(c) Night color cast']
    evidence = []
    for i, row in enumerate(rows):
        gt = row['objects'][0]['text']
        ours = [p for p in predictions['MLPR'][row['image_id']]['pred'] if p['score'] >= .8]
        assert len(ours)==1 and ours[0]['text']==gt
        box = pixel_box(ours[0],row)
        q = np.asarray(row['objects'][0]['quad'])
        lo, hi = np.maximum(box[:2],q.min(0)), np.minimum(box[2:],q.max(0))
        intersection = np.maximum(0,hi-lo).prod()
        union = (box[2:]-box[:2]).prod() + (q.max(0)-q.min(0)).prod()-intersection
        assert intersection/union >= .5
        assert all(not any(p['text']==gt for p in predictions[k][row['image_id']]['pred']) for k in ['HyperLPR3','YOLOv5','YOLOv8'])
        crop, origin, box = context_patch(row, ours[0], width_ratio=3.6)
        ax = fig.add_axes([.005, .69-i*.30, .47, .25])
        ax.imshow(crop)
        box = box - np.tile(origin, 2)
        ax.add_patch(Rectangle(box[:2], box[2]-box[0], box[3]-box[1], fill=False, edgecolor=COLORS['MLPR'], lw=1.6))
        ax.axis('off')
        ax.text(0, 1.03, labels[i], transform=ax.transAxes, va='bottom')
        evidence.append({'image_sha256':row['image_sha256'],'condition':labels[i][4:],
                         'mlpr_exact':True,'all_three_baselines_exact':False})
    ax = fig.add_axes([.58,.23,.36,.65], projection='polar')
    keys = ['e2e_f1','e2e_precision','e2e_recall','full_scene_success_rate','localized_ocr_exact_accuracy']
    labels_r = ['E2E F1','E2E precision','E2E recall','Scene success','OCR exact']
    angles = np.linspace(0,2*np.pi,5,endpoint=False)
    ax.set_theta_offset(np.pi/2);ax.set_theta_direction(-1)
    for name, values in data.items():
        v = [values[k]*100 for k in keys]
        ax.plot(np.r_[angles,angles[0]],v+[v[0]],color=COLORS[name],lw=1.7 if name=='MLPR' else 1,label=name)
        if name=='MLPR':ax.fill(np.r_[angles,angles[0]],v+[v[0]],color=COLORS[name],alpha=.12)
    ax.set_ylim(0,100);ax.set_yticks([25,50,75,100]);ax.set_yticklabels(['25','50','75','100'])
    ax.set_rlabel_position(25);ax.set_xticks(angles);ax.set_xticklabels(labels_r);ax.tick_params(axis='x',pad=5)
    ax.grid(alpha=.3);ax.spines['polar'].set_alpha(.25)
    handles, labels_l = ax.get_legend_handles_labels()
    fig.legend(handles,labels_l,loc='lower right',bbox_to_anchor=(.995,.005),ncol=2,frameon=False,columnspacing=.8,handlelength=1.3)
    fig.savefig(FIG/'teaser.pdf');fig.savefig(FIG/'teaser.png',dpi=220);plt.close(fig)
    (PAPER/'evidence/teaser_selection.json').write_text(json.dumps({'selection':'Three outcome-selected qualitative examples from fixed ID-1000; not representative sampling.', 'examples':evidence,'radar_metrics':keys,'radar_axis_range':[0,100],'correlated_metrics':True},indent=2)+'\n')


def architecture():
    fig,ax = plt.subplots(figsize=(WIDTH,2.65))
    fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,text,color='#edf4f5'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008',facecolor=color,edgecolor='#455a64',lw=.8))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center')
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,lw=.9,color='#455a64'))
    box(.01,.64,.17,.27,'Scene RGB\nGlobal resize\n512 x 896')
    box(.225,.64,.20,.27,'ViT-S/16 + CNN\nFeature pyramid\nStrides 8, 16, 32')
    box(.48,.64,.22,.27,'16 instance queries\n6 detection layers\nBoxes + corners')
    box(.755,.64,.23,.27,'Predicted quadrilaterals\nInverse resize\nNative RGB warp')
    arrow((.18,.775),(.217,.775));arrow((.425,.775),(.472,.775));arrow((.70,.775),(.747,.775))
    ax.plot([.095,.095,.865],[.918,.98,.98],color='#455a64',lw=.8,ls='--')
    arrow((.865,.98),(.865,.918))
    ax.text(.46,.965,'Original RGB',ha='center',va='top')
    box(.755,.19,.23,.27,'64 x 256 RGB crops\nNative encoder\n16 x 64 features')
    box(.48,.19,.22,.27,'Visual province head\n31-way auxiliary loss\nSoft first-token bias')
    box(.225,.19,.20,.27,'8 x 32 fusion\n4-layer text decoder\nInstance transcripts')
    box(.01,.19,.17,.27,'Global stride-4\nRegional memory\n+ instance feature')
    arrow((.865,.64),(.865,.468));arrow((.755,.325),(.708,.325));arrow((.48,.325),(.433,.325));arrow((.18,.325),(.217,.325))
    ax.plot([.325,.325,.095,.095],[.64,.53,.53,.46],color='#455a64',lw=.9)
    arrow((.095,.5),(.095,.468))
    ax.plot([.865,.865,.325],[.19,.075,.075],color=COLORS['MLPR'],lw=.9)
    arrow((.325,.075),(.325,.182))
    ax.text(.60,.025,'Pooled native visual features',ha='center',va='bottom',color=COLORS['MLPR'])
    fig.savefig(FIG/'architecture.pdf');plt.close(fig)


def components():
    candidates = json.loads((ROOT/'data/audits/paper_component_cases/candidates.json').read_text())
    selected = [candidates[i-1] for i in [1,3,5]]
    private = ROOT/'data/audits/paper_component_cases/selected.json'
    private.write_text(json.dumps(selected,ensure_ascii=True,indent=2)+'\n')
    titles = ['(a) Native fusion: province', '(b) Native fusion: digit', '(c) Scale fusion: detail']
    full = read_predictions()['MLPR']
    names = {'\u7696':'Anhui','\u4eac':'Beijing','\u6caa':'Shanghai'}
    def display(text):
        return names.get(text[0],'Province')+' / '+text[1:] if text else 'No output'
    fig = plt.figure(figsize=(WIDTH,1.65))
    provenance = []
    for i, entry in enumerate(selected):
        row = entry['row']
        pred = [p for p in full[row['image_id']]['pred'] if p['score']>=.8][0]
        crop, origin, box = context_patch(row,pred,width_ratio=2.7)
        ax = fig.add_axes([.005+i/3,.31,.318,.56])
        ax.imshow(crop);ax.axis('off')
        ax.text(0,1.06,titles[i],transform=ax.transAxes,va='bottom')
        ax.text(0,-.09,'Full: '+display(entry['full_text']),transform=ax.transAxes,va='top')
        prefix = 'Single: ' if entry['variant']=='single_scale_512' else 'Removed: '
        ax.text(0,-.32,prefix+display(entry['removed_text']),transform=ax.transAxes,va='top')
        provenance.append({'image_sha256':row['image_sha256'],'variant':entry['variant'],'complete_exact':True,'altered_exact':False})
    fig.savefig(FIG/'components.pdf');fig.savefig(FIG/'components.png',dpi=220);plt.close(fig)
    (PAPER/'evidence/component_selection.json').write_text(json.dumps({'selection':'Outcome-selected component-sensitive examples; source labels unchanged.','examples':provenance},indent=2)+'\n')


if __name__=='__main__':
    FIG.mkdir(exist_ok=True)
    teaser();architecture();components()
