"""Province and aligned 1/7 confusion diagnostics on predicted regions only."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from .geometry import box_iou, cxcywh_to_xyxy


def align_characters(truth, prediction):
    dp = np.zeros((len(truth)+1,len(prediction)+1),dtype=int)
    dp[:,0] = np.arange(len(truth)+1)
    dp[0,:] = np.arange(len(prediction)+1)
    for i,a in enumerate(truth,1):
        for j,b in enumerate(prediction,1):
            dp[i,j] = min(dp[i-1,j]+1,dp[i,j-1]+1,dp[i-1,j-1]+(a!=b))
    pairs=[];i,j=len(truth),len(prediction)
    while i or j:
        if i and j and dp[i,j] == dp[i-1,j-1]+(truth[i-1]!=prediction[j-1]):
            pairs.append((truth[i-1],prediction[j-1]));i-=1;j-=1
        elif i and dp[i,j] == dp[i-1,j]+1:
            pairs.append((truth[i-1],''));i-=1
        else:
            pairs.append(('',prediction[j-1]));j-=1
    return pairs[::-1]


def character_diagnostics(records, threshold):
    count = Counter()
    for row in records:
        predictions = [p for p in row['pred'] if p['score'] >= threshold]
        gt = row['gt']
        count['province_gt'] += sum(g['readable'] and bool(g['text']) for g in gt)
        if not predictions or not gt:
            continue
        overlap = box_iou(cxcywh_to_xyxy(torch.tensor([p['box'] for p in predictions])),
                          cxcywh_to_xyxy(torch.tensor([g['box'] for g in gt])))[0].numpy()
        ii,jj = linear_sum_assignment(-((overlap>=.5)*100+overlap))
        for i,j in zip(ii,jj):
            if overlap[i,j] < .5 or not gt[j]['readable'] or not gt[j]['text']:
                continue
            truth,text = gt[j]['text'],predictions[i]['text']
            count['province_localized'] += 1
            count['province_correct'] += bool(text) and truth[0]==text[0]
            for a,b in align_characters(truth,text):
                if a in {'1','7'}:
                    count[f'gt_{a}_localized'] += 1
                    count[f'correct_{a}'] += a==b
                    count[f'{a}_to_{"7" if a=="1" else "1"}'] += b==('7' if a=='1' else '1')
    result = dict(count)
    result['province_accuracy_localized'] = count['province_correct']/max(1,count['province_localized'])
    result['province_e2e_recall'] = count['province_correct']/max(1,count['province_gt'])
    for a,b in [('1','7'),('7','1')]:
        result[f'digit_{a}_accuracy_localized'] = count[f'correct_{a}']/max(1,count[f'gt_{a}_localized'])
        result[f'digit_{a}_to_{b}_rate_localized'] = count[f'{a}_to_{b}']/max(1,count[f'gt_{a}_localized'])
    return result
