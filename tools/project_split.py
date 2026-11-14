"""Build a custom source-stratified 80/10/10 split with identity-group isolation."""

import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np

from lpr.tokenizer import Tokenizer
from prepare_dataset import process

SOURCES=["crpd_multi","crpd_double","ccpd_base","ccpd_green","ccpd_robustness"]


def write_jsonl(path,records):
    with path.open('w') as file:
        for record in records:
            file.write(json.dumps(record,ensure_ascii=True,separators=(',',':'))+'\n')


def identities(record):
    # Include syntactically known strings even when OCR is masked for pixel size.
    return {obj['text'] for obj in record['objects'] if 5<=len(obj['text'])<=16 and not any(c in obj['text'] for c in '?*#$@_~O\u5b57')}


class UnionFind:
    def __init__(self,n):
        self.parent=list(range(n));self.size=[1]*n

    def find(self,i):
        while self.parent[i]!=i:
            self.parent[i]=self.parent[self.parent[i]];i=self.parent[i]
        return i

    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return
        if self.size[a]<self.size[b]:a,b=b,a
        self.parent[b]=a;self.size[a]+=self.size[b]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=Path('data/manifests/mixed'))
    parser.add_argument('--output',type=Path,default=Path('data/manifests/project80'))
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--eval-per-source',type=int,default=300)
    args=parser.parse_args()
    if not (args.input/'READY.json').exists():
        raise RuntimeError('Upstream source screening is not complete')
    args.output.mkdir(parents=True,exist_ok=True)
    records=[];no_ocr=0;curation_masks=Counter();recovered=0
    def accept_record(record):
        for obj in record['objects']:
            text=obj['text']
            reasons=[]
            if not 5<=len(text)<=16 or any(c in text for c in '?*#$@_~') or (record['source'].startswith('ccpd') and 'O' in text):
                reasons.append('missing_or_unsupported_text')
            if '\u5b57' in text:reasons.append('unreadable_text_placeholder')
            quality=obj['quality']
            previous=quality.get('ocr_mask_reasons',[])
            quality['pixel_quality_warnings']=list(dict.fromkeys(quality.get('pixel_quality_warnings',[])+[r for r in previous if r not in reasons]))
            quality['ocr_mask_reasons']=reasons
            obj['text_valid']=not reasons
            curation_masks.update(reasons)
        record['original_split']=record['split']
        records.append(record)
    for source in SOURCES:
        for split in ['train','val','test']:
            path=args.input/f'{source}_{split}.jsonl'
            if path.exists():
                with path.open() as file:
                    for line in file:
                        record=json.loads(line)
                        accept_record(record)
    # Recover source-training images excluded by the earlier pixel-quality
    # policy. The user explicitly accepts blur; pixel metrics are diagnostic.
    rejected=args.input/'rejected.jsonl'
    if rejected.exists():
        for line in rejected.read_text().splitlines():
            item=json.loads(line)
            if item['reason']=='no_usable_ocr_target':
                path=Path(item['image_path'])
                label=None if item['source'].startswith('ccpd') else path.parent.parent/'labels'/(path.stem+'.txt')
                record,error=process((path,item['source'],item['split'],label,(512,896)))
                if record is not None:
                    accept_record(record);recovered+=1
    print(f'Loaded {len(records):,} OCR-eligible source records',flush=True)
    # Conflicting annotation sets for identical pixels are excluded for review.
    by_digest={};conflicts=set();duplicates=0
    for record in records:
        digest=record['image_sha256']
        if digest in by_digest:
            previous=by_digest[digest]
            old={(o['text'],tuple(round(x,2) for point in o['quad'] for x in point)) for o in previous['objects']}
            new={(o['text'],tuple(round(x,2) for point in o['quad'] for x in point)) for o in record['objects']}
            if old!=new:conflicts.add(digest)
            duplicates+=1
        else:
            by_digest[digest]=record
    records=[record for digest,record in by_digest.items() if digest not in conflicts]
    union=UnionFind(len(records));plate_owner={}
    for i,record in enumerate(records):
        for plate in identities(record):
            if plate in plate_owner:union.union(i,plate_owner[plate])
            else:plate_owner[plate]=i
    groups=defaultdict(list)
    for i in range(len(records)):groups[union.find(i)].append(i)
    group_list=list(groups.values())
    rng=random.Random(args.seed);rng.shuffle(group_list)
    group_list.sort(key=len,reverse=True)
    totals=np.array([sum(r['source']==source for r in records) for source in SOURCES],dtype=np.float64)
    targets=totals[:,None]*np.array([.8,.1,.1])[None]
    assigned=np.zeros_like(targets)
    pools={split:[] for split in ['train','val','test']}
    source_index={source:i for i,source in enumerate(SOURCES)}
    for group in group_list:
        counts=np.zeros(len(SOURCES))
        for i in group:counts[source_index[records[i]['source']]]+=1
        deltas=((assigned+counts[:,None]-targets)**2-(assigned-targets)**2)/np.maximum(targets,1)
        split_index=int(deltas.sum(0).argmin())
        assigned[:,split_index]+=counts
        split=['train','val','test'][split_index]
        for i in group:
            record=records[i];record['split']=split;pools[split].append(record)
    # Verify rather than infer that grouping prevents identity and exact-byte leakage.
    id_sets={split:set().union(*(identities(r) for r in pool)) if pool else set() for split,pool in pools.items()}
    hashes={split:{r['image_sha256'] for r in pool} for split,pool in pools.items()}
    leakage={}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        leakage[f'{a}_{b}']={'plate_identities':len(id_sets[a]&id_sets[b]),'image_hashes':len(hashes[a]&hashes[b])}
    if any(any(values.values()) for values in leakage.values()):raise RuntimeError(f'Split leakage: {leakage}')
    selected={}
    for split,pool in pools.items():
        rng.shuffle(pool)
        if split=='train':
            write_jsonl(args.output/'train.jsonl',pool)
        else:
            write_jsonl(args.output/f'{split}_pool.jsonl',pool)
            chosen=[]
            for source in SOURCES:
                candidates=[r for r in pool if r['source']==source]
                limit=None if source=='crpd_multi' else args.eval_per_source
                chosen.extend(candidates if limit is None or len(candidates)<=limit else rng.sample(candidates,limit))
            write_jsonl(args.output/f'{split}.jsonl',chosen);selected[split]=chosen
    preview=[]
    for source in SOURCES:
        candidates=[r for r in selected['val'] if r['source']==source]
        preview.extend(rng.sample(candidates,min(19,len(candidates))))
    write_jsonl(args.output/'val_preview.jsonl',preview)
    tokenizer=Tokenizer(sorted({c for r in pools['train'] for obj in r['objects'] if obj['text_valid'] for c in obj['text']}))
    tokenizer.save(args.output/'vocabulary.json')
    report=json.loads((args.input/'quality_report.json').read_text())
    report['upstream_original_split_report']=str((args.input/'quality_report.json').resolve())
    report.update({'retained_train_images':len(pools['train']),
                   'retained_train_plates':sum(len(r['objects']) for r in pools['train']),
                   'retained_readable_train_plates':sum(o['text_valid'] for r in pools['train'] for o in r['objects']),
                   'training_source_counts':dict(Counter(r['source'] for r in pools['train'])),
                   'source_split_counts':{f'{source}/{split}':sum(r['source']==source for r in pool) for split,pool in pools.items() for source in SOURCES},
                   'project_evaluation_counts':{split:dict(Counter(r['source'] for r in pool)) for split,pool in selected.items()},
                   'split_policy':'Custom source-stratified approximately 80/10/10, grouped by plate identity and exact image content. Official source split membership remains in original_split.',
                   'project_pool_images':len(records),'project_pool_splits':{split:len(pool) for split,pool in pools.items()},
                   'actual_split_fractions':{split:len(pool)/len(records) for split,pool in pools.items()},
                   'plate_identity_groups':len(group_list),'largest_identity_group_images':max(map(len,group_list),default=0),
                   'verified_cross_split_leakage':leakage,'additional_no_ocr_exclusions':no_ocr,
                   'exact_duplicate_records_removed':duplicates,'conflicting_duplicate_pixel_groups_excluded':len(conflicts),
                   'project_curation_masks':dict(curation_masks),
                   'pixel_quality_policy':'Blur, contrast, exposure and scale are diagnostics, not image exclusion or OCR masking criteria. User explicitly accepts blurred cases.',
                   'recovered_pixel_filtered_source_images':recovered,
                   'excluded_duplicate_train_images':duplicates,'protocol':'Custom project split; not an official benchmark. No camera-independence claim.',
                   'ocr_mask_reasons':dict(Counter(reason for r in pools['train'] for obj in r['objects'] for reason in obj['quality']['ocr_mask_reasons']))})
    report['quality_thresholds']['pixel_metrics_action']='diagnostic_only'
    report['upstream_rejection_reasons']=dict(report['rejection_reasons'])
    report['rejection_reasons']={reason:count for reason,count in report['rejection_reasons'].items() if reason!='no_usable_ocr_target'}
    report['rejected_images']=max(0,report['rejected_images']-recovered)
    (args.output/'quality_report.json').write_text(json.dumps(report,indent=2)+'\n')
    if len(pools['train'])<30000:raise RuntimeError('Custom training pool is smaller than required')
    digest=hashlib.file_digest((args.output/'train.jsonl').open('rb'),'sha256').hexdigest()
    ready={'status':'quality_screened_and_grouped','train_images':len(pools['train']),'train_manifest_sha256':digest,
           'coverage_certified_exhaustive':False,'report':'quality_report.json','split_policy':'custom_80_10_10'}
    (args.output/'READY.json').write_text(json.dumps(ready,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
