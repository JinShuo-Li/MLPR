from pathlib import Path
import numpy as np
import pytest
import torch

from lpr.evaluate import metrics
from lpr.losses import detection_losses
from tools.prepare_dataset import parse_ccpd, parse_crpd, assess_object, PROVINCES


def test_ccpd_reading_order_and_eight_characters():
    path = Path("001-0_0-10&20_110&50-110&50_10&50_10&20_110&20-0_0_3_24_25_26_27_28-100-20.jpg")
    obj = parse_ccpd(path)[0]
    assert obj["quad"] == [[10.,20.],[110.,20.],[110.,50.],[10.,50.]]
    assert len(obj["text"]) == 8 and obj["text"][0] == PROVINCES[0]


def test_missing_text_is_localized_not_background(tmp_path):
    path = tmp_path/"label.txt"
    path.write_text("10 20 110 20 110 50 10 50 0 \n")
    obj = parse_crpd(path)[0]
    assert obj["text"] == ""
    image = np.random.default_rng(42).integers(30,220,(80,160,3),dtype=np.uint8)
    assessed = assess_object(obj,image,(512,896))
    assert assessed["quad_valid"] and not assessed["text_valid"]
    assert "missing_or_unsupported_text" in assessed["quality"]["ocr_mask_reasons"]


def test_crpd_counterclockwise_labels_are_repaired(tmp_path):
    path=tmp_path/"label.txt"
    path.write_text("10 20 10 50 110 50 110 20 0 ABCDEFG\n")
    obj=parse_crpd(path)[0]
    assert obj["quad"] == [[10.,20.],[110.,20.],[110.,50.],[10.,50.]]
    assert obj["corner_order_repaired"]


def test_quality_gate_rejects_invalid_geometry():
    obj = {"quad":[[0,0],[1,1],[0,1],[1,0]],"text":"ABCDEFG","text_valid":True}
    with pytest.raises(ValueError,match="geometry"):
        assess_object(obj,np.zeros((40,80,3),dtype=np.uint8),(512,896))


def test_duplicates_are_false_positives_and_unreadable_is_detectable():
    box = [0.5,0.5,0.2,0.1]
    record = {"gt":[{"box":box,"text":"ABCDEFG","readable":True}],
              "pred":[{"box":box,"score":0.9,"text":"ABCDEFG","query":0},
                      {"box":box,"score":0.8,"text":"ABCDEFG","query":1}]}
    result = metrics([record])
    assert result["detection_precision"] == 0.5 and result["detection_recall"] == 1
    assert result["e2e_precision"] == 0.5 and result["duplicate_predictions"] == 1
    record["gt"][0]["readable"] = False
    result = metrics([record])
    assert result["unreadable_detection_recall"] == 1
    assert result["localized_ocr_exact_accuracy"] is None


def test_unknown_regions_do_not_receive_background_loss():
    target = {"boxes":torch.tensor([[0.2,0.2,0.1,0.05]]), "quads":torch.zeros(1,4,2),
              "quad_valid":torch.tensor([False]),"background_supervision":False,"duplicate_background":True}
    outputs = {"boxes":torch.tensor([[[0.2,0.2,0.1,0.05],[0.8,0.8,0.1,0.05]]]),
               "logits":torch.tensor([[[0.,3.],[0.,3.]]])}
    pair = [(torch.tensor([0]),torch.tensor([0]))]
    first = detection_losses(outputs,[target],pair)["class"]
    outputs["logits"][0,1] = torch.tensor([100.,-100.])
    second = detection_losses(outputs,[target],pair)["class"]
    assert torch.allclose(first,second)


def test_padding_is_background_on_incomplete_scenes():
    target={"boxes":torch.tensor([[.2,.2,.1,.05]]),"quads":torch.zeros(1,4,2),"quad_valid":torch.tensor([False]),
            "background_supervision":False,"duplicate_background":True,"valid_extent":torch.tensor([.5,1.])}
    outputs={"boxes":torch.tensor([[[.2,.2,.1,.05],[.8,.8,.1,.05]]]),"logits":torch.tensor([[[0.,3.],[0.,3.]]])}
    pairs=[(torch.tensor([0]),torch.tensor([0]))]
    high_foreground=detection_losses(outputs,[target],pairs)["class"]
    outputs["logits"][0,1]=torch.tensor([3.,0.])
    low_foreground=detection_losses(outputs,[target],pairs)["class"]
    assert low_foreground<high_foreground


def test_synthetic_scenes_preserve_portrait_letterboxing(tmp_path):
    import cv2,json,random
    from lpr.data import PlateDataset
    image=np.full((400,200,3),120,dtype=np.uint8)
    path=tmp_path/'image.jpg';cv2.imwrite(str(path),image)
    record={"image_id":"example","image_path":str(path),"source":"example","coverage":"partial","objects":[
        {"quad":[[40,200],[160,200],[160,240],[40,240]],"text":"ABCDEFG","text_valid":True,"type":0}]}
    manifest=tmp_path/'train.jsonl';manifest.write_text(json.dumps(record)+'\n')
    dataset=PlateDataset(manifest,(512,896),synthetic_probability=1.)
    random.seed(42)
    _,mask,target=dataset[0]
    assert target['background_supervision']
    assert target['resized_size']==(512,256)
    assert torch.allclose(target['valid_extent'],torch.tensor([256/896,1.]))
    assert not mask[:,256:].any()
