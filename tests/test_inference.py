import torch
import numpy as np

from lpr.inference import beam_decode, fuse_predictions, suppress_duplicate_boxes
from lpr.tokenizer import Tokenizer
from lpr.evaluate import calibrate_threshold


class ToyDecoder:
    max_length = 3

    def __call__(self, tokens, memory, valid):
        logits = torch.full((*tokens.shape, 6), -100.)
        if tokens.shape[1] == 1:
            logits[:, -1, 4] = torch.log(torch.tensor(.6))
            logits[:, -1, 5] = torch.log(torch.tensor(.4))
        else:
            for i, row in enumerate(tokens):
                if row[1] == 4:
                    logits[i, -1, 2] = torch.log(torch.tensor(.51))
                    logits[i, -1, 5] = torch.log(torch.tensor(.49))
                else:
                    logits[i, -1, 2] = 0.
        return logits


def test_beam_recovers_more_likely_complete_sequence_and_terminates():
    tokenizer = Tokenizer(['A', 'B'], max_length=3)
    texts, confidence, truncated = beam_decode(ToyDecoder(), torch.zeros(2, 4, 8), tokenizer, width=3)
    assert texts == ['B', 'B']
    assert not truncated.any()
    assert torch.allclose(confidence, torch.full((2,), .4 ** .5))


def test_threshold_recall_floor_prevents_rejecting_hard_plates_to_raise_f1():
    first, second = [.2, .5, .1, .1], [.8, .5, .1, .1]
    records = [{'gt': [{'box': first, 'text': 'A', 'readable': True},
                       {'box': second, 'text': 'B', 'readable': True}],
                'pred': [{'box': first, 'text': 'A', 'score': .9, 'query': 0},
                         {'box': second, 'text': 'X', 'score': .4, 'query': 1}]}]
    assert calibrate_threshold(records, [.1, .5])[0] == .5
    assert calibrate_threshold(records, [.1, .5], minimum_recall=.97)[0] == .1


def test_scale_fusion_matches_geometry_instead_of_query_order_and_ignores_gt_text():
    a, b = [.2, .5, .1, .1], [.8, .5, .1, .1]
    def pred(box, text, confidence, query):
        return dict(box=box, text=text, score=.99, text_confidence=confidence, query=query)
    first = [dict(image_id='example', gt=[{'text': 'unused'}],
                  pred=[pred(a, 'A', .9, 0), pred(b, 'wrong', .6, 1)])]
    second = [dict(image_id='example', gt=[],
                   pred=[pred(b, 'B', .95, 0), pred(a, 'wrong', .7, 1)])]
    fused = fuse_predictions(first, second)
    assert [p['text'] for p in fused[0]['pred']] == ['A', 'B']
    assert len(fused[0]['pred']) == 2
    assert first[0]['pred'][1]['text'] == 'wrong'
    assert fused[0]['gt'] == first[0]['gt']


def test_duplicate_suppression_keeps_highest_score_and_distinct_plates():
    def pred(box, text, score):
        return {'bbox_xyxy': box, 'text': text, 'score': score}
    predictions = [pred([0., 0., 10., 10.], 'A', .7),
                   pred([1., 1., 11., 11.], 'A', .9),
                   pred([100., 100., 110., 110.], 'B', .8)]
    kept = suppress_duplicate_boxes(predictions, .5)
    assert [p['text'] for p in kept] == ['A', 'B']
    assert kept[0]['score'] == .9
    assert len(suppress_duplicate_boxes(predictions, .9)) == 3
    assert suppress_duplicate_boxes(predictions, 0) is predictions


def test_duplicate_suppression_accepts_normalized_cxcywh_boxes():
    predictions = [{'box': [.5, .5, .2, .1], 'text': 'A', 'score': .9},
                   {'box': [.5, .5, .2, .1], 'text': 'A', 'score': .8}]
    assert len(suppress_duplicate_boxes(predictions, .5)) == 1


def test_image_inference_suppresses_post_fusion_duplicates(monkeypatch):
    from lpr import infer
    def fake_predict(model, tokenizer, path, size, threshold, device, protocol, **kwargs):
        return [{'bbox_xyxy': [20., 40., 120., 80.], 'quad': [[20,40],[120,40],[120,80],[20,80]],
                 'presence_confidence': .95, 'text_confidence': .9, 'text': 'AB12345', 'query': 0},
                {'bbox_xyxy': [22., 41., 121., 81.], 'quad': [[22,41],[121,41],[121,81],[22,81]],
                 'presence_confidence': .9, 'text_confidence': .85, 'text': 'AB12345', 'query': 1}]
    monkeypatch.setattr(infer, 'predict', fake_predict)
    protocol = dict(image_size=[512,896], scales=[[512,896],[768,1344]], text_score_weight=1.)
    predictions = infer.predict_multiscale(None, None, np.zeros((100, 200, 3), np.uint8), protocol, .5, 'cpu', dedup_iou=.5)
    assert len(predictions) == 1 and predictions[0]['query'] == 0


def test_image_inference_fuses_original_pixel_coordinates_without_gt(monkeypatch):
    from lpr import infer
    calls = []
    def fake_predict(model, tokenizer, path, size, threshold, device, protocol, **kwargs):
        calls.append(size)
        return [{'bbox_xyxy': [20., 40., 120., 80.], 'quad': [[20,40],[120,40],[120,80],[20,80]],
                 'presence_confidence': .9, 'text_confidence': .8 if len(calls) == 1 else .95,
                 'text': 'wrong' if len(calls) == 1 else 'AB12345', 'query': 0}]
    monkeypatch.setattr(infer, 'predict', fake_predict)
    protocol = dict(image_size=[512,896], scales=[[512,896],[768,1344]], text_score_weight=1.)
    predictions = infer.predict_multiscale(None, None, np.zeros((100, 200, 3), np.uint8), protocol, .5, 'cpu')
    assert calls == protocol['scales']
    assert len(predictions) == 1 and predictions[0]['text'] == 'AB12345'
    assert predictions[0]['bbox_xyxy'] == [20.,40.,120.,80.]
    assert abs(predictions[0]['score'] - .855) < 1e-6
