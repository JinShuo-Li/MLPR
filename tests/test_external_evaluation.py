from tools.evaluate_external import crop_metrics, run_signature
from tools.prepare_external_evaluation import normalize_lsv_text


def test_crop_scoring_distinguishes_top1_duplicates_and_identity_weighting():
    records = [
        {'gt': [{'text': 'A'}], 'pred': [{'text': 'A', 'score': .9}]},
        {'gt': [{'text': 'A'}], 'pred': [{'text': 'A', 'score': .9}]},
        {'gt': [{'text': 'A'}], 'pred': [{'text': 'A', 'score': .9}, {'text': 'X', 'score': .8}]},
        {'gt': [{'text': 'B'}], 'pred': []},
    ]
    result = crop_metrics(records, .5)
    assert result['top1_exact_accuracy'] == .75
    assert result['strict_single_output_accuracy'] == .5
    assert result['label_identity_macro_top1_accuracy'] == .5
    assert result['top1_character_error_rate'] == .25
    assert result['no_accepted_output_images'] == 1
    assert result['multiple_accepted_output_images'] == 1


def test_lsv_normalization_removes_separators_but_preserves_unreadable_markers():
    assert normalize_lsv_text('A-１２３４５') == 'A12345'
    assert normalize_lsv_text('##-###') == '#####'


def test_cache_signature_tracks_weights_labels_and_protocol_not_resource_batches(tmp_path):
    checkpoint, manifest = tmp_path / 'weights', tmp_path / 'manifest'
    checkpoint.write_bytes(b'original weights')
    manifest.write_text('original labels')
    protocol = {'threshold': .5, 'batch_size': 8, 'region_batch_size': 32}
    original = run_signature(checkpoint, protocol, [manifest])
    assert run_signature(checkpoint, {**protocol, 'batch_size': 4}, [manifest]) == original
    assert run_signature(checkpoint, {**protocol, 'threshold': .9}, [manifest]) != original
    manifest.write_text('changed labels')
    assert run_signature(checkpoint, protocol, [manifest]) != original
    manifest.write_text('original labels')
    checkpoint.write_bytes(b'changed weights')
    assert run_signature(checkpoint, protocol, [manifest]) != original
