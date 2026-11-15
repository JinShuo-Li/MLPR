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
sys.path.insert(0, str(ROOT))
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


def _comparison_crop(row, aspect=2.2):
    image = Image.open(row['image_path']).convert('RGB')
    quad = np.asarray(row['objects'][0]['quad'])
    a, b = quad.min(0), quad.max(0)
    width = min(image.width, (b[0]-a[0])*1.28)
    height = width/aspect
    center = (a+b)/2
    x = int(max(0,min(image.width-width,center[0]-width/2)))
    y = int(max(0,min(image.height-height,center[1]-height/2)))
    return image.crop((x,y,int(x+width),int(y+height))), np.array([x,y])


PROVINCE_CODES = {'\u7696':'AH','\u82cf':'JS','\u7ca4':'GD','\u6e58':'HN','\u6caa':'SH','\u8d63':'JX',
                  '\u5ddd':'SC','\u6842':'GX','\u9102':'HB','\u4eac':'BJ'}
METHOD_COLORS = {'HyperLPR3':'#76acb7','YOLOv5':'#c6a24e','YOLOv8':'#8e9ec5','MLPR':'#c14785'}


def _latin_plate(text):
    if not text:
        return 'No output'
    code = PROVINCE_CODES.get(text[0])
    if code is None:
        raise ValueError('Add a documented Latin display code for this province.')
    return code+'-'+text[1:]


def _colored_prediction(fig, x, y, predicted, target, correct=False):
    import difflib
    from matplotlib.font_manager import FontProperties
    from figure_style import FONT_SIZE
    if predicted == 'No output':
        fig.text(x,y,predicted,ha='center',va='top',color='#c94946')
        return
    colors = ['#31373b']*len(predicted)
    for tag, _, _, start, end in difflib.SequenceMatcher(None,target,predicted,autojunk=False).get_opcodes():
        if tag != 'equal':
            colors[start:end] = ['#c94946']*(end-start)
    if '-' in predicted and predicted.split('-',1)[0] != target.split('-',1)[0]:
        colors[:predicted.index('-')] = ['#c94946']*predicted.index('-')
    if correct:
        colors = ['#087b68']*len(predicted)
    fp = FontProperties(family='Times New Roman',size=FONT_SIZE)
    renderer = fig.canvas.get_renderer()
    widths = [renderer.get_text_width_height_descent(char,fp,False)[0] for char in predicted]
    total = sum(widths)/fig.bbox.width
    current = x-total/2
    for char,width,color in zip(predicted,widths,colors):
        fig.text(current,y,char,va='top',color=color)
        current += width/fig.bbox.width


def teaser():
    rows = json.loads((ROOT/'data/audits/paper_teaser_v2/selected.json').read_text())
    predictions = read_predictions()
    models = ['HyperLPR3','YOLOv5','YOLOv8','MLPR']
    data = {'MLPR':json.loads((ROOT/'reports/id_sample_step33000/results.json').read_text())['metrics']}
    for name,filename in [('HyperLPR3','hyperlpr3_high'),('YOLOv5','yolov5_plate'),('YOLOv8','yolov8_plate')]:
        data[name] = json.loads((ROOT/'reports/id_baselines_v1'/f'{filename}.json').read_text())['metrics']
    height=3.15
    fig=plt.figure(figsize=(WIDTH,height))
    left=.03;column_width=1.10;gap=.065
    for j,method in enumerate(models):
        x=left+j*(column_width+gap)+column_width/2
        fig.text(x/WIDTH,3.00/height,method,ha='center',va='center',color=METHOD_COLORS[method],fontweight='bold')
    conditions=['(a) Perspective','(b) Reflection','(c) Headlight glare']
    evidence=[]
    for i,row in enumerate(rows):
        truth=row['objects'][0]['text'];display_truth=_latin_plate(truth)
        title_y=2.77-i*.91
        fig.text(left/WIDTH,title_y/height,conditions[i]+'   GT: '+display_truth,va='bottom')
        crop,origin=_comparison_crop(row)
        row_exact={}
        for j,method in enumerate(models):
            x=left+j*(column_width+gap);bottom=title_y-.54
            ax=fig.add_axes([x/WIDTH,bottom/height,column_width/WIDTH,.50/height])
            ax.imshow(crop,aspect='auto');ax.set_xlim(0,crop.width);ax.set_ylim(crop.height,0);ax.axis('off')
            threshold=.8 if method=='MLPR' else 0.
            accepted=sorted((p for p in predictions[method][row['image_id']]['pred'] if p['score']>=threshold),key=lambda p:p['score'],reverse=True)
            if len(accepted)>1:
                raise ValueError('Choose a single-output display example or show every output explicitly.')
            exact=bool(accepted and accepted[0]['text']==truth)
            row_exact[method]=exact
            if method=='MLPR':
                assert exact
            else:
                assert not exact
            for pred in accepted:
                box=pixel_box(pred,row)-np.tile(origin,2)
                ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,
                                      edgecolor='#087b68' if exact else '#c94946',lw=.95))
                if exact:
                    q=np.asarray(row['objects'][0]['quad'])-origin
                    lo=np.maximum(box[:2],q.min(0));hi=np.minimum(box[2:],q.max(0))
                    inter=np.maximum(hi-lo,0).prod();union=(box[2:]-box[:2]).prod()+(q.max(0)-q.min(0)).prod()-inter
                    assert inter/union>=.5
            _colored_prediction(fig,(x+column_width/2)/WIDTH,(bottom-.045)/height,
                                _latin_plate(accepted[0]['text']) if accepted else 'No output',display_truth,exact)
        evidence.append({'image_sha256':row['image_sha256'],'condition':conditions[i][4:],
                         'mlpr_exact':True,'all_three_baselines_exact':False,
                         'per_model_exact':row_exact,'mlpr_iou_at_least_0_5':True})
    # An explicit, raw-percentage dot comparison highlights the recognition gap.
    ax=fig.add_axes([5.30/WIDTH,.65/height,1.51/WIDTH,2.03/height])
    keys=['e2e_f1','e2e_precision','e2e_recall','full_scene_success_rate','localized_ocr_exact_accuracy']
    labels=['E2E F1','E2E P','E2E R','Scene','OCR']
    for i,key in enumerate(keys):
        y=4-i
        values={method:data[method][key]*100 for method in models}
        ax.plot([min(values.values()),max(values.values())],[y,y],color='#dedee2',lw=1.0,zorder=0)
        strongest=max(values[k] for k in models if k!='MLPR')
        ax.plot([strongest,values['MLPR']],[y,y],color=METHOD_COLORS['MLPR'],lw=2.0,zorder=1)
        for method in models:
            ax.scatter(values[method],y,s=24 if method=='MLPR' else 15,
                       color=METHOD_COLORS[method],marker='D' if method=='MLPR' else 'o',
                       edgecolors='white',linewidths=.35,zorder=3)
        ax.text(values['MLPR']+1.1,y,f"{values['MLPR']:.2f}",va='center',color=METHOD_COLORS['MLPR'])
    ax.set_xlim(70,109);ax.set_ylim(-.45,4.45)
    ax.set_yticks(range(5));ax.set_yticklabels(labels[::-1]);ax.set_xticks([70,80,90,100])
    ax.tick_params(axis='y',length=0,pad=4);ax.tick_params(axis='x',length=2,pad=2)
    ax.grid(axis='x',color='#e9e9ed',lw=.6);ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#bfc0c4')
    fig.text(5.86/WIDTH,3.00/height,'ID-1000 (%)',ha='center',va='center',fontweight='bold')
    gain=(data['MLPR']['e2e_f1']-data['HyperLPR3']['e2e_f1'])*100
    fig.text(5.86/WIDTH,2.79/height,f'+{gain:.2f} pp E2E F1',ha='center',va='center',color=METHOD_COLORS['MLPR'])
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],color=METHOD_COLORS[m],marker='D' if m=='MLPR' else 'o',ls='',markersize=4,label=m) for m in models]
    fig.legend(handles=handles,loc='lower right',bbox_to_anchor=(.995,.015),ncol=2,frameon=False,
               columnspacing=.5,handletextpad=.25,handlelength=.7,borderaxespad=0,labelspacing=.2)
    fig.savefig(FIG/'teaser.pdf');fig.savefig(FIG/'teaser.png',dpi=260);plt.close(fig)
    (PAPER/'evidence/teaser_selection.json').write_text(json.dumps({'selection':'Three newly inspected, outcome-selected cases from fixed ID-1000; not representative sampling.',
        'layout':{'case_rows':3,'model_columns':4,'model_order':models,'same_display_crop_for_all_models':True},
        'examples':evidence,'quantitative_metrics':keys,'quantitative_display':'Raw-percentage paired dot comparison; axis ticks at 70, 80, 90, 100.',
        'baseline_outputs':'All accepted outputs shown; no target-conditioned candidate selection.',
        'province_display':'Latin province abbreviations replace only the first glyph for Times New Roman labels; scoring uses original strings.'},indent=2)+'\n')


def export_architecture_assets(row, predictions, image, native_quads, model_crops):
    """Export only the authorized illustration, preserving native source pixels."""
    import hashlib
    import shutil
    from PIL import ImageDraw
    directory=PAPER/'assets/architecture'
    directory.mkdir(parents=True,exist_ok=True)
    source=directory/'source_scene.jpg'
    shutil.copyfile(row['image_path'],source)
    if Image.open(source).format!='JPEG':
        raise ValueError('Use the actual source encoding for the scene copy.')
    overlay=Image.fromarray(image.copy())
    pen=ImageDraw.Draw(overlay)
    manifest={'source_sha256':row['image_sha256'],'source_resolution_wh':[image.shape[1],image.shape[0]],
              'source_copy_byte_identical':True,'plate_order':'Prediction order; top-to-bottom in the architecture figure.',
              'source_crop_policy':'Exact RGB pixel slices from the original scene. No resize, warp, or interpolation.',
              'model_crop_policy':'The exact 256 x 64 predicted-quadrilateral projective inputs used in the figure.',
              'plates':[],'files':{}}
    for i,(pred,quad,crop) in enumerate(zip(predictions,native_quads,model_crops),1):
        lower=np.maximum(np.floor(quad.min(0)).astype(int),[0,0])
        upper=np.minimum(np.ceil(quad.max(0)).astype(int)+1,[image.shape[1],image.shape[0]])
        x0,y0=lower.tolist();x1,y1=upper.tolist()
        if x1<=x0 or y1<=y0:
            raise ValueError('An architecture crop lies outside the source.')
        raw=image[y0:y1,x0:x1]
        raw_name=f'plate_{i:02d}_source.png'
        model_name=f'plate_{i:02d}_model.png'
        Image.fromarray(raw).save(directory/raw_name)
        Image.fromarray(crop).save(directory/model_name)
        box=pixel_box(pred,row)
        pen.rectangle(tuple(box),outline=(214,84,97),width=3)
        manifest['plates'].append({'index':i,'display_text':_latin_plate(pred['text']),
            'source_bbox_xyxy':[x0,y0,x1,y1],'source_crop':raw_name,'model_crop':model_name,
            'source_resolution_wh':[raw.shape[1],raw.shape[0]],'model_resolution_wh':[crop.shape[1],crop.shape[0]]})
        assert np.array_equal(np.asarray(Image.open(directory/raw_name).convert('RGB')),raw)
    overlay.save(directory/'predicted_scene.png')
    stack=Image.new('RGB',(model_crops[0].shape[1],sum(c.shape[0] for c in model_crops)))
    offset=0
    for crop in model_crops:
        stack.paste(Image.fromarray(crop),(0,offset));offset+=crop.shape[0]
    stack.save(directory/'plate_stack.png')
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in ['.jpg','.png']:
            continue
        manifest['files'][path.name]={'resolution_wh':list(Image.open(path).size),
                                    'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    assert hashlib.sha256(source.read_bytes()).hexdigest()==row['image_sha256']
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def architecture():
    from matplotlib.patches import Polygon,Circle
    import cv2
    from tools.benchmark_protocol import load_frozen_benchmark
    _,rows=load_frozen_benchmark()
    row=next(r for r in rows if r['image_id']=='crpd_multi/test/48_1225')
    full=read_predictions()['MLPR'][row['image_id']]
    predictions=[p for p in full['pred'] if p['score']>=.8]
    assert len(predictions)==3
    image=np.asarray(Image.open(row['image_path']).convert('RGB'))
    h,w=image.shape[:2];scale=min(512/h,896/w)
    factors=np.array([896*w/round(w*scale),512*h/round(h*scale)])
    crops=[]
    native_quads=[]
    for pred in predictions:
        native=np.float32(np.asarray(pred['quad'])*factors)
        native_quads.append(native)
        destination=np.float32([[0,0],[255,0],[255,63],[0,63]])
        crops.append(cv2.warpPerspective(image,cv2.getPerspectiveTransform(native,destination),(256,64)))
    assets=export_architecture_assets(row,predictions,image,native_quads,crops)
    height=3.35
    fig,ax=plt.subplots(figsize=(WIDTH,height));fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,WIDTH),ylim=(0,height));ax.axis('off')
    def arrow(points,color='#33383d',dashed=False):
        for a,b in zip(points[:-2],points[1:-1]):
            ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=.8,ls='--' if dashed else '-')
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=8,
                                    lw=.8,color=color,linestyle='--' if dashed else '-',zorder=5))
    def encoder(x,y,width,height,text,reverse=False):
        points=[(x,y),(x,y+height),(x+width,y+height*.78),(x+width,y+height*.22)]
        if reverse:points=[(x,y+height*.22),(x,y+height*.78),(x+width,y+height),(x+width,y)]
        ax.add_patch(Polygon(points,facecolor='#c9dcf0' if not reverse else '#f2c9cb',edgecolor='#6d7c8a',lw=.8))
        ax.text(x+width/2,y+height/2,text,ha='center',va='center')
    def transformer(x,y,width,height,text,color):
        for dx,dy in [(0.07,0.07),(0.035,0.035),(0,0)]:
            ax.add_patch(Rectangle((x+dx,y+dy),width,height,facecolor=color,edgecolor='#83909c',lw=.65))
        ax.text(x+width/2,y+height/2,text,ha='center',va='center')
    tensor_level = 2.0
    def tensor(x,y,width=.34,height=.43,color='#cbd8e9'):
        nonlocal tensor_level
        z=tensor_level;tensor_level+=.2
        depth=.10
        ax.add_patch(Polygon([(x,y+height),(x+depth,y+height+depth),(x+width+depth,y+height+depth),(x+width,y+height)],facecolor='#e6edf5',edgecolor='#8493a2',lw=.55,zorder=z))
        ax.add_patch(Polygon([(x+width,y),(x+width+depth,y+depth),(x+width+depth,y+height+depth),(x+width,y+height)],facecolor='#aebfd0',edgecolor='#8493a2',lw=.55,zorder=z))
        ax.add_patch(Rectangle((x,y),width,height,facecolor=color,edgecolor='#8493a2',lw=.55,zorder=z))
        for f in [.25,.5,.75]:
            ax.plot([x+width*f]*2,[y,y+height],color='#9dabb9',lw=.35,zorder=z+.05)
            ax.plot([x,x+width],[y+height*f]*2,color='#9dabb9',lw=.35,zorder=z+.05)
    ax.add_patch(FancyBboxPatch((1.10,1.95),4.13,.88,boxstyle='round,pad=.04',facecolor='#edf3fa',edgecolor='none',zorder=-2))
    ax.add_patch(FancyBboxPatch((1.10,.53),5.52,.88,boxstyle='round,pad=.04',facecolor='#faf0f0',edgecolor='none',zorder=-2))
    ax.imshow(image,extent=(.12,1.00,2.09,2.59),zorder=2)
    ax.text(.56,1.85,'Input scene',ha='center')
    encoder(1.25,2.02,.76,.72,'ViT-S/16\n+ CNN')
    tensor(2.30,2.11,.40,.47)
    tensor(2.40,2.20,.29,.34)
    tensor(2.49,2.29,.20,.22)
    ax.text(2.57,1.85,'Pyramid',ha='center')
    transformer(3.13,2.05,.90,.64,'Query decoder\n6 layers','#e8c8c9')
    for i in range(16):
        ax.add_patch(Rectangle((3.12+i*.055,2.98),.037,.07,facecolor='#b6cce5',edgecolor='#6b83a2',lw=.35))
    ax.text(3.55,3.11,'16 queries',ha='center')
    arrow([(3.55,2.96),(3.55,2.79)])
    ax.add_patch(Rectangle((4.24,2.15),.69,.43,facecolor='#eee1bf',edgecolor='#aa9c7d',lw=.8))
    ax.text(4.585,2.365,'Box +\nquad heads',ha='center',va='center')
    ax.imshow(image,extent=(5.45,6.48,2.07,2.65),zorder=2)
    for pred in predictions:
        box=pixel_box(pred,row)
        x1=5.45+box[0]/w*1.03;y1=2.65-box[3]/h*.58
        ax.add_patch(Rectangle((x1,y1),(box[2]-box[0])/w*1.03,(box[3]-box[1])/h*.58,fill=False,edgecolor='#d65461',lw=.8,zorder=4))
    ax.text(5.96,2.78,'Predicted plates',ha='center')
    arrow([(1.02,2.37),(1.23,2.37)]);arrow([(2.03,2.37),(2.27,2.37)])
    arrow([(2.82,2.37),(3.10,2.37)]);arrow([(4.13,2.37),(4.22,2.37)]);arrow([(4.95,2.37),(5.42,2.37)])
    # A native-pixel bypass and predicted geometry meet at the projective crop.
    arrow([(.56,2.63),(.56,3.24),(6.73,3.24),(6.73,.98),(6.56,.98)],color='#929ca5',dashed=True)
    ax.text(5.70,3.20,'Native RGB',ha='center',va='top')
    arrow([(5.96,2.05),(5.96,1.43)])
    ax.text(6.22,1.59,'Warp',ha='center')
    for i,crop in enumerate(crops):
        y=.60+(len(crops)-1-i)*.255
        ax.imshow(crop,extent=(5.58,6.56,y,y+.245),zorder=2)
        ax.add_patch(Rectangle((5.58,y),.98,.245,fill=False,edgecolor='#aa9296',lw=.45,zorder=3))
    ax.text(6.07,.40,'64 x 256 crops',ha='center')
    encoder(4.36,.64,.78,.70,'Native\nencoder',reverse=True)
    tensor(3.70,.78,.32,.43,color='#e8c5ca')
    ax.text(3.91,.57,'16 x 64',ha='center')
    ax.add_patch(Circle((3.25,.98),.125,facecolor='white',edgecolor='#4a555e',lw=.85))
    ax.plot([3.18,3.32],[.98,.98],color='#4a555e',lw=.8);ax.plot([3.25,3.25],[.91,1.05],color='#4a555e',lw=.8)
    tensor(2.58,.78,.29,.42,color='#d3cce6')
    ax.text(2.77,.57,'8 x 32',ha='center')
    transformer(1.28,.66,.85,.63,'Text decoder\n4 layers','#d8d5eb')
    for i,pred in enumerate(predictions):
        ax.text(.10,1.19-i*.22,_latin_plate(pred['text']),ha='left',va='center',color='#087b68')
    ax.text(.55,.48,'Transcripts',ha='center')
    arrow([(5.55,.98),(5.17,.98)]);arrow([(4.33,.98),(4.15,.98)])
    arrow([(3.67,.98),(3.40,.98)],color='#bd586b');arrow([(3.11,.98),(2.99,.98)])
    ax.text(3.52,1.15,'Pool',ha='center',va='bottom',color='#a95666')
    ax.text(3.52,.80,'Gate',ha='center',va='top',color='#a95666')
    arrow([(2.55,.98),(2.23,.98)]);arrow([(1.25,.98),(.98,.98)])
    # Shared global memory and instance conditioning are separate from native pixels.
    arrow([(1.63,2.00),(1.63,1.65),(3.25,1.65),(3.25,1.12)])
    ax.text(2.35,1.69,'Global memory',ha='center')
    arrow([(3.27,2.02),(3.27,1.44),(2.77,1.44),(2.77,1.31)])
    ax.text(2.92,1.48,'Instance',ha='center')
    ax.add_patch(FancyBboxPatch((2.83,.12),1.14,.30,boxstyle='round,pad=.025',facecolor='#eee0b8',edgecolor='#b4a371',lw=.65))
    ax.text(3.40,.27,'Province head',ha='center',va='center')
    arrow([(4.03,.78),(4.20,.78),(4.20,.27),(4.01,.27)])
    arrow([(2.80,.27),(1.72,.27),(1.72,.62)],color='#ab8a37')
    ax.text(2.22,.30,'Soft bias',ha='center',va='bottom',color='#8c712b')
    fig.savefig(FIG/'architecture.pdf');fig.savefig(FIG/'architecture.png',dpi=260);plt.close(fig)
    (PAPER/'evidence/architecture_example.json').write_text(json.dumps({'image_sha256':row['image_sha256'],
        'accepted_predictions':3,'native_crops':'Projective crops from recorded predicted quadrilaterals.',
        'feature_volumes':'Schematic tensor illustrations, not measured activation maps.',
        'source_resolution_wh':assets['source_resolution_wh'],'standalone_assets':'paper/assets/architecture/manifest.json'},indent=2)+'\n')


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
