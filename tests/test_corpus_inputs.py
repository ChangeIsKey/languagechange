import json

import pandas as pd
import pytest
import spacy
from spacy.language import Language

from ui.corpus_inputs import extract_text_file, extract_usages, read_table, usages_from_table


@Language.component('ui_test_pos')
def tag_example(doc):
    for token in doc:
        token.pos_ = 'NOUN' if token.text.lower() == 'bank' else 'VERB'
        token.lemma_ = token.text.lower()
    return doc


def test_whitespace_preserves_original_offsets_and_does_not_strip_punctuation():
    text = 'A  Bank\tby the bank, and bank'
    usages = extract_usages(text, 'bank', tokenizer='whitespace')
    assert [u.offsets for u in usages] == [(3, 7), (25, 29)]
    assert all(u.text()[slice(*u.offsets)].lower() == 'bank' for u in usages)


def test_text_file_uses_paragraph_contexts():
    usages = extract_text_file('first bank\nsecond bank', 'bank', tokenizer='whitespace')
    assert [usage.text() for usage in usages] == ['first bank', 'second bank']
    assert all(usage.text()[slice(*usage.offsets)] == 'bank' for usage in usages)


def test_spacy_sentence_offsets_and_pos_filter():
    nlp = spacy.blank('en')
    nlp.add_pipe('sentencizer')
    nlp.add_pipe('ui_test_pos', name='tagger')
    usages = extract_usages('Wait! Bank, please.', 'bank', nlp=nlp, pos='NOUN')
    assert len(usages) == 1
    assert usages[0].text()[slice(*usages[0].offsets)] == 'Bank'
    assert usages[0].pos_tag == 'NOUN'
    assert not extract_usages('A bank.', 'bank', nlp=nlp, pos='VERB')


@pytest.mark.parametrize('name,data', [
    ('input.csv', b'text,date,source\nThe bank,1900,doc1\n'),
    ('input.tsv', b'text\tdate\tsource\nThe bank\t1900\tdoc1\n'),
    ('input.json', b'[{"text":"The bank","date":"1900","source":"doc1"}]'),
    ('input.jsonl', b'{"text":"The bank","date":"1900","source":"doc1"}\n'),
])
def test_structured_inputs_preserve_date_and_source(name, data):
    frame = read_table(data, name)
    usages = usages_from_table(frame, 'text', 'bank', tokenizer='whitespace', date_column='date', source_column='source')
    assert len(usages) == 1
    assert usages[0].text()[slice(*usages[0].offsets)] == 'bank'
    assert str(usages[0].time) == '1900'
    assert usages[0].source_id == 'doc1'


def test_parquet_text_rows_and_preextracted_offsets():
    frame = pd.DataFrame([{'text': 'A bank, here', 'offsets': [2, 6]}])
    usages = usages_from_table(read_table(frame.to_parquet(index=False), 'data.parquet'), 'text', 'bank', offsets_column='offsets')
    assert len(usages) == 1 and usages[0].text()[slice(*usages[0].offsets)] == 'bank'


@pytest.mark.parametrize('offsets', [[-1, 4], [1, 100], [3, 3], [True, 4], 'bad'])
def test_invalid_preextracted_offsets_fail(offsets):
    frame = pd.DataFrame([{'text': 'A bank', 'offsets': offsets}])
    with pytest.raises(ValueError, match='Row 1: offsets'):
        usages_from_table(frame, 'text', 'bank', offsets_column='offsets')


def test_nested_json_without_a_text_mapping_is_not_silently_flattened():
    frame = read_table(json.dumps([{'nested': {'text': 'bank'}}]).encode(), 'data.json')
    assert list(frame.columns) == ['nested']
    with pytest.raises(ValueError, match='text strings'):
        usages_from_table(frame, 'nested', 'bank', tokenizer='whitespace')
