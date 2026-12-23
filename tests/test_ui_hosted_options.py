from ui.workflows import corpus_source_options


def test_local_path_options_can_be_disabled(monkeypatch):
    monkeypatch.setenv('LANGUAGECHANGE_LOCAL_PATHS', 'false')
    assert corpus_source_options(comparison=True) == ['Upload Parquet files', 'Upload text files', 'Upload JSON/JSONL files', 'Upload CSV/TSV files']
    assert corpus_source_options() == ['Upload file']


def test_local_path_options_available_to_local_users(monkeypatch):
    monkeypatch.delenv('LANGUAGECHANGE_LOCAL_PATHS', raising=False)
    assert 'Parquet paths on this computer' in corpus_source_options(comparison=True)
    assert 'Parquet path on this computer' in corpus_source_options()
