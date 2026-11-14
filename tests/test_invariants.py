import torch
import pytest

from lpr.geometry import sample_quads, box_corners
from lpr.losses import match, SetCriterion, make_denoising, recognition_loss
from lpr.model import PlateModel
from lpr.tokenizer import Tokenizer

torch.set_num_threads(2)


def target(boxes, texts=None):
    boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    return {"boxes": boxes, "quads": box_corners(boxes), "quad_valid": torch.ones(len(boxes), dtype=torch.bool),
            "texts": texts or ["ABCDE"] * len(boxes), "text_valid": torch.ones(len(boxes), dtype=torch.bool),
            "types": torch.zeros(len(boxes), dtype=torch.long), "background_supervision": True}


def test_identity_sampling_and_coordinate_gradients():
    feature = torch.arange(16).float().reshape(1, 1, 4, 4).requires_grad_()
    quad = torch.tensor([[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]], requires_grad=True)
    result = sample_quads(feature, torch.tensor([0]), quad, (4, 4))
    assert torch.allclose(result, feature, atol=1e-5)
    result.sum().backward()
    assert torch.isfinite(quad.grad).all() and feature.grad is not None


def test_packed_regions_preserve_instance_order_and_gradients():
    feature=torch.arange(32).float().reshape(2,1,4,4).requires_grad_()
    quad=torch.tensor([[[0.,0.],[1.,0.],[1.,1.],[0.,1.]]]).repeat(3,1,1)
    ids=torch.tensor([1,0,1])
    result=sample_quads(feature,ids,quad,(4,4))
    assert torch.allclose(result,feature[ids],atol=1e-5)
    result.sum().backward()
    assert torch.allclose(feature.grad[0],torch.ones_like(feature.grad[0]))
    assert torch.allclose(feature.grad[1],torch.ones_like(feature.grad[1])*2)


def test_permutation_invariance_and_identical_text_instances():
    gt = target([[0.2, 0.2, 0.15, 0.05], [0.8, 0.6, 0.15, 0.05]])
    outputs = {"boxes": torch.cat((gt["boxes"][None], torch.rand(1, 2, 4)), 1),
               "logits": torch.tensor([[[0., 4.], [0., 4.], [4., 0.], [4., 0.]]]), "aux": [], "dn": None}
    outputs["quads"] = box_corners(outputs["boxes"])
    original, _, pairs = SetCriterion()(outputs, [gt])
    permuted = {k: v.flip(0) if isinstance(v, torch.Tensor) else list(reversed(v)) if isinstance(v, list) else v for k, v in gt.items()}
    other, _, _ = SetCriterion()(outputs, [permuted])
    assert torch.allclose(original, other, atol=1e-6)
    assert len(pairs[0][0].unique()) == 2
    with pytest.raises(ValueError, match="capacity"):
        match({k: v[:, :1] for k, v in outputs.items() if isinstance(v, torch.Tensor)}, [gt])


def test_empty_scene_and_unreadable_text():
    tokenizer = Tokenizer(list("ABCDE"))
    model = PlateModel(len(tokenizer), pretrained=False, dim=64, heads=4, detection_layers=2, text_layers=1)
    outputs = model(torch.randn(1, 3, 64, 96), torch.ones(1, 64, 96, dtype=torch.bool))
    loss, _, assignment = SetCriterion()(outputs, [target([])])
    assert torch.isfinite(loss)
    text_loss, count = recognition_loss(model, outputs, [target([])], assignment, tokenizer)
    assert count == 0 and text_loss.item() == 0
    gt = target([[0.5, 0.5, 0.2, 0.1]])
    gt["text_valid"][:] = False
    _, _, assignment = SetCriterion()(outputs, [gt])
    text_loss, count = recognition_loss(model, outputs, [gt], assignment, tokenizer)
    assert count == 0 and text_loss.item() == 0
    loss.backward()
    assert model.class_heads[-1].weight.grad is not None


def test_denoising_cannot_leak_into_normal_queries():
    torch.manual_seed(42)
    model = PlateModel(10, pretrained=False, dim=64, heads=4, detection_layers=2, text_layers=1).eval()
    images = torch.randn(1, 3, 64, 96)
    valid = torch.ones(1, 64, 96, dtype=torch.bool)
    dn = make_denoising([target([[0.5, 0.5, 0.2, 0.1]])], 16)
    with torch.no_grad():
        baseline = model(images, valid)
        conditioned = model(images, valid, dn)
    assert dn["attention_mask"][:16, 16:].all()
    assert torch.allclose(baseline["boxes"], conditioned["boxes"], atol=2e-6)
    assert torch.allclose(baseline["logits"], conditioned["logits"], atol=2e-6)


def test_unmatched_queries_do_not_receive_text_and_lengths_are_checked():
    tokenizer = Tokenizer(list("ABCDE"), max_length=5)
    with pytest.raises(ValueError, match="maximum"):
        tokenizer.encode(["ABCDEA"], "cpu")
    with pytest.raises(ValueError, match="Unsupported"):
        tokenizer.encode(["ABZDE"], "cpu")
    model = PlateModel(len(tokenizer), pretrained=False, dim=64, heads=4, detection_layers=1, text_layers=1)
    outputs = model(torch.randn(1, 3, 64, 96), torch.ones(1, 64, 96, dtype=torch.bool))
    gt = target([[0.5, 0.5, 0.2, 0.1]])
    pairs = match(outputs, [gt])
    loss, count = recognition_loss(model, outputs, [gt], pairs, tokenizer, gt_probability=1)
    assert count == 1 and torch.isfinite(loss)
    loss.backward()
    assert model.text.output.weight.grad is not None
