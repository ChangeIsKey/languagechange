import numpy as np
import pytest

from ui.embedding_progress import ProgressEncoder


class FakeEncoder:
    def encode(self, usages, batch_size=8):
        return np.array([[value] for value in usages])


def test_progress_tracks_completed_usages_across_groups():
    updates = []
    encoder = ProgressEncoder(FakeEncoder(), 12, lambda done, total: updates.append((done, total)))
    first = encoder.encode(list(range(10)))
    second = encoder.encode([10, 11])
    assert updates == [(8, 12), (10, 12), (12, 12)]
    assert np.concatenate([first, second]).ravel().tolist() == list(range(12))


def test_failed_batch_does_not_report_completion():
    class BrokenEncoder:
        def encode(self, usages, batch_size=8):
            raise RuntimeError('Model failed')

    updates = []
    encoder = ProgressEncoder(BrokenEncoder(), 2, lambda *args: updates.append(args))
    with pytest.raises(RuntimeError, match='Model failed'):
        encoder.encode([1, 2])
    assert updates == []


def test_pipeline_reports_only_the_sampled_usages():
    from languagechange.corpora import Line
    from languagechange.models.change.metrics import APD
    from languagechange.pipeline import CDPipeline
    from languagechange.search import SearchTerm

    class UsageEncoder:
        def encode(self, usages, batch_size=8):
            return np.array([[1.0, float(i + 1)] for i, _ in enumerate(usages)])

    usage = Line(tokens=['bank'], lemmas=['bank']).search(SearchTerm(lemma='bank'))[0]
    updates = []
    encoder = ProgressEncoder(UsageEncoder(), 6, lambda done, total: updates.append((done, total)))
    pipeline = CDPipeline({'bank': {'first': [usage] * 5, 'second': [usage] * 5}},
                          encoder, APD(), usage_cache_dir=None)
    sampled, embeddings, _, _ = pipeline.run_pipeline(n_sampled_usages=3, random_seed=42)
    assert [len(group) for group in sampled['bank'].values()] == [3, 3]
    assert [len(group) for group in embeddings['bank'].values()] == [3, 3]
    assert updates == [(3, 6), (6, 6)]
