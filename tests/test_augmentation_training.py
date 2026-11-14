from copy import deepcopy
import random

import numpy as np
import torch
from torch.nn import functional as F

from lpr.augmentation import crop_scene, plate_center_crop, rotate_scene
from lpr.losses import weighted_text_loss
from lpr.recognition_diagnostics import align_characters, character_diagnostics
from lpr.sampling import province_balanced_weights
from lpr.tokenizer import Tokenizer


def scene():
    return {'objects':[
        {'quad':[[20,20],[60,20],[60,40],[20,40]],'text':'A','text_valid':True,'instance_id':'a'},
        {'quad':[[80,20],[120,20],[120,40],[80,40]],'text':'B','text_valid':True,'instance_id':'b'}],
        'ignore_polygons':[[[130,10],[150,10],[150,30],[130,30]]], 'background_supervision':False}


def test_crop_does_not_supervise_cut_neighbor_as_full_text_or_background():
    record=scene();original=deepcopy(record)
    out,image=crop_scene(record,np.zeros((100,180,3),np.uint8),(10,10,100,80))
    assert record==original
    assert image.shape==(70,90,3)
    assert [o['instance_id'] for o in out['objects']]==['a']
    assert out['objects'][0]['quad']==[[10,10],[50,10],[50,30],[10,30]]
    assert len(out['ignore_polygons'])==1
    assert not out['background_supervision']
    assert np.asarray(out['ignore_polygons'][0])[:,0].max()==90


def test_rotation_keeps_corner_order_and_complete_instances_inside_expanded_canvas():
    record=scene();image=np.zeros((100,180,3),np.uint8)
    for angle in [-15,0,15]:
        out,rotated=rotate_scene(record,image,angle)
        assert [o['text'] for o in out['objects']]==['A','B']
        for before,after in zip(record['objects'],out['objects']):
            a,b=np.array(before['quad']),np.array(after['quad'])
            assert np.allclose(np.linalg.norm(a[1:]-a[:-1],axis=1),np.linalg.norm(b[1:]-b[:-1],axis=1),atol=1e-4)
            assert (b>=-1e-4).all() and (b<=[rotated.shape[1],rotated.shape[0]]).all()
    random.seed(31)
    for _ in range(100):
        out,_=plate_center_crop(record,image)
        assert out['objects']
        assert all(o['text']=={'a':'A','b':'B'}[o['instance_id']] for o in out['objects'])


def test_capped_sampling_boosts_rare_province_without_unbounded_weight():
    records=[{'source':'same','objects':[{'text':p+'A11111','text_valid':True}]} for p in ['\u7696']*90+['\u5ddd']*10]
    weights,report=province_balanced_weights(records,{'same':1},power=.5,cap=3)
    probability=report['expected_readable_province_probabilities']['\u5ddd']
    assert .1<probability<.5
    assert max(weights)/min(weights)<=9


def test_weighted_loss_preserves_padding_and_one_seven_margin_direction():
    tokenizer=Tokenizer(['\u7696','A','1','7'])
    tokens=tokenizer.encode(['\u7696A1'],'cpu');target=tokens[:,1:]
    logits=torch.zeros((1,target.shape[1],len(tokenizer)),requires_grad=True)
    baseline=weighted_text_loss(logits,tokens,tokenizer)
    expected=F.cross_entropy(logits.transpose(1,2),target,ignore_index=tokenizer.PAD)
    assert torch.allclose(baseline,expected)
    settings={'province_weight':2.,'digit_17_weight':1.5,'digit_17_margin_weight':.1}
    value=weighted_text_loss(logits,tokens,tokenizer,settings);value.backward()
    assert torch.isfinite(value)
    assert logits.grad[0,2,tokenizer.mapping['1']]<0
    assert logits.grad[0,2,tokenizer.mapping['7']]>0
    altered=logits.detach().clone();altered[target==tokenizer.PAD]=100
    assert torch.allclose(value.detach(),weighted_text_loss(altered,tokens,tokenizer,settings))


def test_diagnostic_alignment_does_not_shift_digit_counts_after_insertion():
    assert ('1','1') in align_characters('A17','AX17')
    box=[.5,.5,.4,.2]
    row={'gt':[{'box':box,'text':'\u7696A17','readable':True}],
         'pred':[{'box':box,'text':'\u5dddA77','score':.9}]}
    values=character_diagnostics([row],.8)
    assert values['province_accuracy_localized']==0
    assert values['digit_1_to_7_rate_localized']==1
    assert values['digit_7_accuracy_localized']==1


def test_rare_secondary_province_does_not_boost_common_primary():
    common={'text':'\u7696A11111','text_valid':True}
    rare={'text':'\u5dddA11111','text_valid':True}
    rows=[{'source':'same','objects':[common]} for _ in range(90)]
    rows += [{'source':'same','objects':[rare]}, {'source':'same','objects':[common,rare]}]
    weights,_=province_balanced_weights(rows,{'same':1})
    assert weights[-1]==weights[0]
    assert weights[-2]>weights[-1]
