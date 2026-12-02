import numpy as np
import pytest

from languagechange.models.change.metrics import AMD
from languagechange.usages import TargetUsage
from ui.comparison_analysis import apd_evidence, definition_distances, nearest_pairs, reference_usages, repeated_scores


def example():
    return {
        "sampled": {
            "First text": [TargetUsage("bank by river", (0, 4)), TargetUsage("bank loans", (0, 4))],
            "Second text": [TargetUsage("river bank", (6, 10)), TargetUsage("bank money", (0, 4)),
                            TargetUsage("the bank", (4, 8))],
        },
        "embeddings": {"First text": np.array([[1., 0.], [0., 1.]]),
                       "Second text": np.array([[1., 0.], [0., 1.], [1., 0.]])},
        "labels": {"First text": [0, 1], "Second text": [0, 1, 0]},
    }


def test_amd_directional_and_symmetric_unequal_groups():
    first = np.array([[1., 0.]])
    second = np.array([[1., 0.], [0., 1.]])
    metric = AMD()
    assert metric.directional_scores(first, second) == pytest.approx((0, .5))
    assert metric.compute_scores(first, second) == pytest.approx(.25)
    assert metric.directional_scores(second, first) == pytest.approx((.5, 0))
    with pytest.raises(ValueError):
        metric.compute_scores([[0, 0]], second)


def test_pairs_keep_context_alignment_in_both_directions():
    result = example()
    pairs = nearest_pairs(result, "First text")
    assert pairs["Closest usage"].tolist() == ["river bank", "bank money"]
    reverse = nearest_pairs(result, "Second text")
    assert reverse["Closest usage"].tolist() == ["bank by river", "bank loans", "bank by river"]
    result["sampled"]["First text"].pop()
    with pytest.raises(ValueError, match="aligned"):
        nearest_pairs(result, "First text")


def test_apd_evidence_uses_all_pairs_and_preserves_context_alignment():
    result = example()
    score, count, closest = apd_evidence(result, limit=2)
    assert score == pytest.approx(0.5)
    assert count == 6
    assert closest["Cosine distance"].tolist() == pytest.approx([0, 0])
    _, _, distant = apd_evidence(result, largest=True, limit=2)
    assert distant["Cosine distance"].tolist() == pytest.approx([1, 1])
    for row in distant.to_dict("records"):
        assert row["Corpus 1 usage"] == result["sampled"]["First text"][row["Corpus 1 index"]].text()
        assert row["Corpus 2 usage"] == result["sampled"]["Second text"][row["Corpus 2 index"]].text()
    result["sampled"]["First text"].pop()
    with pytest.raises(ValueError, match="aligned"):
        apd_evidence(result)


@pytest.mark.parametrize("metric", ["AMD", "APD", "PRT", "JSD"])
def test_balanced_sampling_is_reproducible(metric):
    a, n = repeated_scores(example(), metric, 12, 5)
    b, _ = repeated_scores(example(), metric, 12, 5)
    assert n == 2
    assert a.equals(b)
    assert np.isfinite(a["Score"]).all()


def test_definition_template_and_distances_are_aligned():
    inputs = reference_usages("bank", ["river edge", "financial institution"])
    assert inputs[0].text() == "bank: river edge"
    assert inputs[0].offsets == (0, 4)
    frame = definition_distances(example(), ["river edge", "financial institution"], np.eye(2))
    assert frame.iloc[0]["D1"] == pytest.approx(0)
    assert frame.iloc[0]["D2"] == pytest.approx(1)
    assert frame.iloc[2]["Context"] == "river bank"
    with pytest.raises(ValueError, match="aligned"):
        definition_distances(example(), ["one"], np.eye(2))


def test_evidence_page_and_sampling_in_streamlit(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import languagechange.models.representation.contextualized as contextualized

    class FakeEncoder:
        def __init__(self, **kwargs):
            pass

        def encode(self, usages):
            return np.eye(2)[:len(usages)]

    monkeypatch.setattr(contextualized, "XL_LEXEME", FakeEncoder)

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui" / "app.py"), default_timeout=60)
    result = example()
    result.update(word="bank", filenames=("first.txt", "second.txt"), counts=(2, 3), score=0.0)
    app.session_state["comparison"] = result
    app.session_state["navigation"] = "Evidence"
    app.run()
    assert not app.exception
    assert any(metric.label == "APD" for metric in app.metric)
    assert not any(metric.label == "AMD" for metric in app.metric)
    assert not any(metric.label == "Cross-corpus pairs" for metric in app.metric)
    assert not any(s.label in {"Pairs to inspect", "Inspect a pair"} for s in app.selectbox)
    assert "AMD" not in next(s for s in app.selectbox if s.label == "Metric for sampling").options
    next(button for button in app.button if button.label == "Calculate repeated samples").click().run()
    assert not app.exception
    assert any(metric.label == "Mean" for metric in app.metric)
    app.text_area[0].set_value("river edge\nfinancial institution")
    next(button for button in app.button if button.label == "Compare with definitions").click().run()
    assert not app.exception
    assert "evidence_definitions" in app.session_state
    assert app.session_state["evidence_definitions"][1].iloc[0]["D1"] == pytest.approx(0)
