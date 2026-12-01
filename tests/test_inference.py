import pytest
import torch

from lpr.inference import beam_decode, fuse_predictions
from lpr.model import TextDecoder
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


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("\u6d59007", "\u6d59O07"),
        ("\u6d59O07", "\u6d59O07"),
        ("\u6d59A07", "\u6d59A07"),
        ("\u8b66007", "\u8b66007"),
        ("A007", "A007"),
        ("\u6d59", "\u6d59"),
        ("", ""),
    ],
)
def test_prediction_decode_corrects_only_zero_after_province_code(raw, expected):
    tokenizer = Tokenizer(["\u6d59", "\u8b66", "A", "O", "0", "7"])
    tokens = tokenizer.encode([raw], "cpu")[0, 1:]
    assert tokenizer.decode(tokens) == raw
    assert tokenizer.decode_prediction(tokens) == expected


@pytest.mark.parametrize("beam_width", [1, 3])
def test_greedy_and_beam_correct_prediction_with_legacy_vocabulary(monkeypatch, beam_width):
    tokenizer = Tokenizer(["\u6d59", "0", "7"])
    decoder = TextDecoder(len(tokenizer), dim=8, heads=2, layers=1, max_length=4)
    sequence = tokenizer.encode(["\u6d59007"], "cpu")[0, 1:]

    def forward(tokens, memory, valid=None, province_bias=None):
        logits = memory.new_full((*tokens.shape, len(tokenizer)), -20.)
        logits[:, -1, sequence[tokens.shape[1] - 1]] = 0.
        return logits

    monkeypatch.setattr(decoder, "forward", forward)
    memory = torch.zeros(1, 2, 8)
    corrected, confidence, truncated = beam_decode(decoder, memory, tokenizer, width=beam_width)
    monkeypatch.setattr(tokenizer, "decode_prediction", tokenizer.decode)
    raw, raw_confidence, raw_truncated = beam_decode(decoder, memory, tokenizer, width=beam_width)

    assert raw == ["\u6d59007"]
    assert corrected == ["\u6d59O07"]
    assert torch.equal(confidence, raw_confidence)
    assert torch.equal(truncated, raw_truncated)
    assert not truncated.any()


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


def test_image_inference_fuses_original_pixel_coordinates_without_gt(monkeypatch):
    from lpr import infer
    calls = []
    def fake_predict(model, tokenizer, path, size, threshold, device, protocol):
        calls.append(size)
        return [{'bbox_xyxy': [20., 40., 120., 80.], 'quad': [[20,40],[120,40],[120,80],[20,80]],
                 'presence_confidence': .9, 'text_confidence': .8 if len(calls) == 1 else .95,
                 'text': 'wrong' if len(calls) == 1 else 'AB12345', 'query': 0}]
    monkeypatch.setattr(infer, 'predict', fake_predict)
    protocol = dict(image_size=[512,896], scales=[[512,896],[768,1344]], text_score_weight=1.)
    predictions = infer.predict_multiscale(None, None, 'unused.jpg', protocol, .5, 'cpu')
    assert calls == protocol['scales']
    assert len(predictions) == 1 and predictions[0]['text'] == 'AB12345'
    assert predictions[0]['bbox_xyxy'] == [20.,40.,120.,80.]
    assert abs(predictions[0]['score'] - .855) < 1e-6
