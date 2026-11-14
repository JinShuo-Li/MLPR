import pytest

from tools.freeze_independent_validation import reviewed_record
from tools.evaluate_independent_validation import remove_ignored_predictions


def test_unreadable_ambiguous_and_background_are_distinct():
    candidate = dict(case='C000', width=100, height=100, image_path='scene.jpg', image_sha256='hash')
    decision = dict(scene_review_complete=True, crop_review_complete=True, model_predictions_seen=False,
                    reviewer='assistant_visual_review', objects=[
                        dict(bbox=[10, 10, 30, 20], text='', text_valid=False),
                        dict(bbox=[40, 10, 60, 20], text='', text_valid=False, ignore_detection=True),
                        dict(bbox=[70, 10, 90, 20], text='', text_valid=False, reject_as_background=True)])
    row = reviewed_record(candidate, decision)
    assert len(row['objects']) == len(row['ignore_polygons']) == 1
    assert row['objects'][0]['text_valid'] is False
    assert row['objects'][0]['quad_valid'] is False
    assert row['evaluation_role'] == 'detection_supplement'
    decision['model_predictions_seen'] = True
    with pytest.raises(ValueError):
        reviewed_record(candidate, decision)


def test_ignore_keeps_regular_gt_duplicates_and_penalizes_outside_false_positives():
    annotation = dict(image_id='test', width=100, height=50,
                      ignore_polygons=[[[0, 0], [50, 0], [50, 25], [0, 25]]])
    # The 50-pixel-tall image is bottom-padded in a 100x100 input.
    gt = dict(box=[.2, .1, .2, .1], text='ABC', readable=True)
    duplicate = dict(box=gt['box'], score=.9, query=0, text='ABC')
    hidden = dict(box=[.4, .2, .1, .05], score=.9, query=1, text='X')
    outside = dict(box=[.8, .4, .1, .05], score=.9, query=2, text='Y')
    raw = [dict(image_id='test', gt=[gt], pred=[duplicate, duplicate.copy(), hidden, outside])]
    scored = remove_ignored_predictions(raw, [annotation], (100, 100))[0]
    assert len(scored['pred']) == 3
    assert scored['ignored_predictions'] == [hidden]
    assert len(raw[0]['pred']) == 4
