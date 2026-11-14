"""Restore existing parameter/Adam state while adding native ROI modules or vocabulary rows."""

from collections import OrderedDict
from copy import deepcopy

import torch


def group_key(name, parameter):
    return (name.startswith('backbone.vit.'),
            parameter.ndim>=2 and not any(x in name for x in ['embedding','positions','references','queries']))


def restore_model(model, state, tokenizer):
    old_vocabulary = state['vocabulary']['characters']
    if tokenizer.characters[:len(old_vocabulary)] != old_vocabulary:
        raise ValueError('Existing vocabulary order must remain unchanged')
    if tokenizer.max_length != state['vocabulary']['max_length']:
        raise ValueError('Existing sequence length must remain unchanged')
    current = model.state_dict()
    expanded = []
    for name,value in state['model'].items():
        if name not in current:
            raise ValueError(f'Unexpected old model parameter: {name}')
        if current[name].shape==value.shape:
            current[name] = value
        elif name in {'text.embedding.weight','text.output.weight','text.output.bias'} and current[name].shape[1:]==value.shape[1:] and current[name].shape[0]>value.shape[0]:
            current[name][:len(value)] = value
            current[name][len(value):] = value[tokenizer.mapping['0']]
            if name=='text.output.bias':
                current[name][len(value):] -= 6.
            expanded.append(name)
        else:
            raise ValueError(f'Unsupported parameter shape migration: {name}')
    missing = set(current)-set(state['model'])
    if any(not (n.startswith(('native_encoder.','province_head.')) or n in {'native_gate','native_updates'}) for n in missing):
        raise ValueError(f'Unexpected missing existing model state: {missing}')
    model.load_state_dict(current)
    if model.native_roi and not any(k.startswith('native_encoder.') for k in state['model']):
        model.native_encoder.detail.load_state_dict(model.backbone.detail[:6].state_dict())
        model.native_encoder.projection.load_state_dict(model.backbone.rec_proj.state_dict())
    return {'new_model_state_entries':sorted(missing),'expanded_vocabulary_parameters':expanded,
            'old_vocabulary_size':len(old_vocabulary)+4,'new_vocabulary_size':len(tokenizer)}


def restore_optimizer(model, optimizer, state):
    named = dict(model.named_parameters())
    if all('parameter_names' in g for g in state['optimizer']['param_groups']):
        old_groups = [(group_key(g['parameter_names'][0],named[g['parameter_names'][0]]),g['parameter_names'])
                      for g in state['optimizer']['param_groups']]
    else:
        old_order = OrderedDict()
        for name,parameter in model.named_parameters():
            if name in state['model']:
                old_order.setdefault(group_key(name,parameter),[]).append(name)
        old_groups = list(old_order.items())
    if len(old_groups)!=len(state['optimizer']['param_groups']):
        raise ValueError('Checkpoint optimizer group structure is unsupported')
    old_by_name, old_hyperparameters = {}, {}
    for (key,names),group in zip(old_groups,state['optimizer']['param_groups']):
        if len(names)!=len(group['params']):
            raise ValueError('Checkpoint optimizer parameter correspondence changed')
        for name,index in zip(names,group['params']):
            old_hyperparameters[name] = {k:v for k,v in group.items() if k!='params'}
            if index in state['optimizer']['state']:
                old_by_name[name] = state['optimizer']['state'][index]
    parameter_names = {id(p):name for name,p in model.named_parameters()}
    restored = optimizer.state_dict()
    restored['state'] = {}
    restored_count = 0
    for actual,serialized in zip(optimizer.param_groups,restored['param_groups']):
        names = [parameter_names[id(p)] for p in actual['params']]
        existing = all(n in state['model'] for n in names)
        if existing:
            serialized.update(old_hyperparameters[names[0]])
            serialized['parameter_names'] = names
        for name,index in zip(names,serialized['params']):
            if name not in old_by_name:
                continue
            entry = deepcopy(old_by_name[name])
            for field in ['exp_avg','exp_avg_sq','max_exp_avg_sq']:
                if field not in entry or entry[field].shape==named[name].shape:
                    continue
                old = entry[field]
                if old.shape!=state['model'][name].shape:
                    raise ValueError(f'Unexpected optimizer tensor shape: {name}')
                value = torch.zeros_like(named[name],device='cpu')
                value[:len(old)] = old
                entry[field] = value
            restored['state'][index] = entry
            restored_count += 1
    optimizer.load_state_dict(restored)
    return {'restored_adam_parameter_states':restored_count,
            'new_parameter_states_start_empty':sum(n not in state['model'] for n in named)}
