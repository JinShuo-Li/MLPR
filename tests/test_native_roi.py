from collections import OrderedDict
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from lpr.checkpoint_migration import group_key,restore_model,restore_optimizer
from lpr.city_o import within_one_edit
from lpr.model import TextDecoder
from lpr.native_roi import attach_native_context,crop_native_regions,ProvinceHead
from lpr.tokenizer import Tokenizer


def test_native_crop_uses_letterbox_inverse_and_preserves_batch_order():
    images=[np.full((400,600,3),color,np.uint8) for color in [(255,0,0),(0,0,255)]]
    outputs={}
    attach_native_context(outputs,[{'native_image':im,'resized_size':(100,150)} for im in images],(100,200))
    native=np.float32([[50,100],[250,100],[250,200],[50,200]])
    quads=torch.tensor(np.stack([native/[800,400]]*2),dtype=torch.float32)
    crops,masks=crop_native_regions(outputs,torch.tensor([1,0]),quads)
    assert crops.shape==(2,64,256,3) and masks.min()==255
    assert np.all(crops[0]==[0,0,255]) and np.all(crops[1]==[255,0,0])
    quads[:]=float('nan')
    crops,masks=crop_native_regions(outputs,torch.tensor([1,0]),quads)
    assert not masks.any() and not crops.any()


def test_province_attention_and_first_token_bias_have_gradients():
    head=ProvinceHead(32,31)
    feature=torch.randn(2,32,16,64,requires_grad=True)
    logits=head(feature,torch.ones(2,1,16,64,dtype=torch.bool),torch.zeros(1,1024,32))
    nn.functional.cross_entropy(logits,torch.tensor([1,2])).backward()
    assert feature.grad.abs().sum()>0
    decoder=TextDecoder(40,dim=32,heads=4,layers=1,province_token_ids=list(range(4,35)),city_o_token_id=39)
    memory=torch.randn(2,16,32);tokens=torch.tensor([[1,4,5],[1,4,6]])
    baseline=decoder(tokens,memory)
    bias=torch.zeros(2,31);bias[:,0]=2
    changed=decoder(tokens,memory,province_bias=bias)
    assert torch.allclose(changed[:,0,4]-baseline[:,0,4],torch.full((2,),2.),atol=1e-5)
    assert torch.allclose(changed[:,1:],baseline[:,1:])
    assert (changed[:,[0,2],39]==-1e4).all()
    assert (changed[:,1,39]>-1e4).all()


class MigrationToy(nn.Module):
    def __init__(self,size,extra=False):
        super().__init__();self.native_roi=False
        self.text=nn.Module();self.text.embedding=nn.Embedding(size,8);self.text.output=nn.Linear(8,size)
        if extra:self.province_head=nn.Linear(8,31)


def optimizer_for(model,old_state=None):
    groups=OrderedDict()
    for name,p in model.named_parameters():
        added=old_state is not None and name not in old_state['model']
        groups.setdefault((*group_key(name,p),added),[]).append(p)
    return torch.optim.AdamW([{'params':ps,'lr':.001} for ps in groups.values()])


def test_migration_preserves_old_adam_moments_and_zeros_new_vocabulary_rows():
    old_vocabulary=Tokenizer(['0','A'])
    old=MigrationToy(len(old_vocabulary));optimizer=optimizer_for(old)
    sum(p.square().sum() for p in old.parameters()).backward();optimizer.step()
    state={'model':deepcopy(old.state_dict()),'optimizer':deepcopy(optimizer.state_dict()),
           'vocabulary':{'characters':old_vocabulary.characters,'max_length':16}}
    vocabulary=Tokenizer(['0','A','O']);new=MigrationToy(len(vocabulary),extra=True)
    migrated=optimizer_for(new,state);restore_model(new,state,vocabulary);report=restore_optimizer(new,migrated,state)
    assert report['restored_adam_parameter_states']==3
    for name,p in new.named_parameters():
        if name.startswith('province_head'):
            assert p not in migrated.state
        else:
            assert torch.equal(p[:len(old_vocabulary)],state['model'][name])
            assert not migrated.state[p]['exp_avg'][-1].any()
    old_parameter=old.text.embedding.weight;new_parameter=new.text.embedding.weight
    assert torch.equal(optimizer.state[old_parameter]['exp_avg'],migrated.state[new_parameter]['exp_avg'][:-1])
    assert optimizer.state[old_parameter]['step']==migrated.state[new_parameter]['step']


def test_procedural_identity_guard_handles_substitution_insertion_and_deletion():
    assert within_one_edit('AB12345','AB12346')
    assert within_one_edit('AB12345','AB1234')
    assert within_one_edit('AB12345','AXB12345')
    assert not within_one_edit('AB12345','AC12346')
