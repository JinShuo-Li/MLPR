from tools.validation_isolation import isolation_conflicts, one_edit_neighbor


def test_identity_guard_catches_mislabel_variants_and_length_changes():
    reference = {'AB12345', 'CD67890'}
    assert one_edit_neighbor('AB12345', reference) == 'AB12345'
    assert one_edit_neighbor('AB12346', reference) == 'AB12345'
    assert one_edit_neighbor('AB1234', reference) == 'AB12345'
    assert one_edit_neighbor('AB123450', reference) == 'AB12345'
    assert one_edit_neighbor('XY54321', reference) is None


def test_all_objects_and_reserved_source_bytes_are_protected():
    validation = [{'image_sha256': 'val', 'objects': [{'text': 'AB12345', 'text_valid': True}]}]
    training = [
        {'image_id': 'secondary-match', 'image_sha256': 'different',
         'objects': [{'text': 'XY54321'}, {'text': 'AB12346'}]},
        {'image_id': 'reserved-source', 'image_sha256': 'archive', 'objects': []},
        {'image_id': 'clean', 'image_sha256': 'clean', 'objects': [{'text': 'XY54321'}]},
    ]
    assert [r['image_id'] for r in isolation_conflicts(training, validation, ['archive'])] == [
        'secondary-match', 'reserved-source']
