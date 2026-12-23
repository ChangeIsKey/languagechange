import pandas as pd
import pytest
from ui.workflows import search_parquet, search_parquet_path


def test_plain_lemmas_ignore_case_and_keep_context(tmp_path):
    path = tmp_path / 'plain.parquet'
    pd.DataFrame([
        {'id': 'a', 'token': 'The', 'lemma': 'the', 'date': '1880-01-01'},
        {'id': 'a', 'token': 'Bank', 'lemma': 'BANK', 'date': '1880-01-01'},
        {'id': 'b', 'token': 'banking', 'lemma': 'banking', 'date': '1881-01-01'},
    ]).to_parquet(path, index=False)
    results = search_parquet_path(path, 'bank')
    assert len(results) == 1
    assert results[0].text() == 'The Bank'
    assert results[0].text()[slice(*results[0].offsets)] == 'Bank'
    assert str(results[0].time) == '1880-01-01'
    uploaded = search_parquet(path.read_bytes(), 'bank')
    assert len(uploaded) == 1 and uploaded[0].text() == 'The Bank'


def test_pipe_delimited_lemmas_and_sentence_id(tmp_path):
    path = tmp_path / 'pipe.parquet'
    pd.DataFrame([
        {'sentence_id': 'a', 'token': 'Män', 'lemma': '|MAN|människor|'},
        {'sentence_id': 'a', 'token': 'gick', 'lemma': '|gå|'},
        {'sentence_id': 'b', 'token': 'människa', 'lemma': '|människa|human|'},
        {'sentence_id': 'c', 'token': 'man', 'lemma': '|annat|man|'},
        {'sentence_id': 'd', 'token': 'Man', 'lemma': '|'},
    ]).to_parquet(path, index=False)
    results = search_parquet_path(path, 'man')
    assert [u.text() for u in results] == ['Män gick', 'man', 'Man']
    assert results[0].text()[slice(*results[0].offsets)] == 'Män'


def test_exact_token_and_missing_id(tmp_path):
    path = tmp_path / 'fallback.parquet'
    pd.DataFrame([{'id': 'a', 'token': 'Man', 'lemma': '|'},
                  {'id': 'b', 'token': 'human', 'lemma': '|'}]).to_parquet(path, index=False)
    results = search_parquet_path(path, 'man')
    assert [u.text() for u in results] == ['Man']
    assert not search_parquet_path(path, 'absent')
    pd.DataFrame([{'token': 'man', 'lemma': 'man'}]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match='id or sentence_id'):
        search_parquet_path(path, 'man')


def test_lemma_whitespace_does_not_match_partial_words(tmp_path):
    path = tmp_path / 'spaces.parquet'
    pd.DataFrame([
        {'id': 'a', 'token': 'Män', 'lemma': ' | man | människa | '},
        {'id': 'b', 'token': 'Mannen', 'lemma': ' man '},
        {'id': 'c', 'token': 'människa', 'lemma': '|människa|'},
    ]).to_parquet(path, index=False)
    assert [u.text() for u in search_parquet_path(path, 'man')] == ['Män', 'Mannen']


def test_parquet_can_filter_existing_pos_column(tmp_path):
    path = tmp_path / 'pos.parquet'
    pd.DataFrame([{'id': 'a', 'token': 'bank', 'lemma': 'bank', 'pos': 'NOUN'},
                  {'id': 'b', 'token': 'bank', 'lemma': 'bank', 'pos': 'VERB'}]).to_parquet(path, index=False)
    assert len(search_parquet_path(path, 'bank', pos='noun')) == 1
    assert len(search_parquet_path(path, 'bank', pos='VERB')) == 1
    assert len(search_parquet_path(path, 'bank')) == 2
