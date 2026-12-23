import bz2
from pathlib import Path

import pytest

from languagechange.corpora import SprakBankenCorpus, ParquetCorpus
from languagechange.search import SearchTerm


@pytest.fixture(scope="module")
def xml_corpus(tmp_path_factory):
    path = tmp_path_factory.mktemp("corpus") / "sample.xml.bz2"
    xml = '''<corpus>
      <text date="2004-01-02"><sentence id="1">
        <token lemma="|kvinna|" pos="NN">Kvinnan</token>
        <token lemma="|se|" pos="VB">ser</token>
        <token lemma="|man|" pos="NN">mannen</token>
      </sentence></text>
      <text date="2005-03-04"><sentence id="2">
        <token lemma="|man|" pos="NN">Mannen</token>
        <token lemma="|möta|" pos="VB">möter</token>
        <token lemma="|kvinna|" pos="NN">kvinnan</token>
      </sentence></text>
    </corpus>'''
    path.write_bytes(bz2.compress(xml.encode("utf-8")))
    return SprakBankenCorpus(str(path))


@pytest.fixture(scope="module")
def parquet_corpus(xml_corpus):
    pq_corpus = xml_corpus.cast_to_parquet()

    parquet_path = xml_corpus.path.replace(".xml.bz2", ".parquet")
    assert Path(parquet_path).exists(), f"Expected parquet file was not created: {parquet_path}"

    return pq_corpus


def test_xml_and_parquet_search_results_match(xml_corpus, parquet_corpus):
    search_terms = [SearchTerm(lemma="kvinna"), SearchTerm(lemma="man")]

    xml_results = xml_corpus.search(search_terms)
    parquet_results = parquet_corpus.search(search_terms)

    assert xml_results.keys() == parquet_results.keys()

    for term in xml_results.keys():
        assert len(xml_results[term]) == 2
        assert len(parquet_results[term]) == len(xml_results[term])
        for u1, u2 in zip(xml_results[term], parquet_results[term]):
            assert u1.text() == u2.text()
            assert u1.offsets == u2.offsets
            assert u1.time == u2.time

