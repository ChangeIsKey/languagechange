import pandas as pd
import pytest
from ui.workflows import series_score_frame, time_series_chart


@pytest.mark.parametrize('mode, expected', [
    ('consecutive', [(2, 4), (4, 7)]),
    ('compare_to_first', [(2, 4), (2, 7)]),
    ('compare_to_last', [(2, 7), (4, 7)]),
])
def test_hover_counts_follow_both_periods(mode, expected):
    frame = series_score_frame(['1780', '1782', '1790'], [2, 4, 7], [.1, .2], mode)
    assert list(zip(frame['From samples'], frame['To samples'])) == expected
    chart = time_series_chart(frame, 'APD', mode).to_dict()
    assert [item['field'] for item in chart['encoding']['tooltip']] == [
        'From', 'To', 'Score', 'From samples', 'To samples']


def test_older_results_without_counts_can_still_be_rendered():
    frame = pd.DataFrame([{'From': '1780', 'To': '1782', 'Score': .2}])
    assert len(time_series_chart(frame, 'APD', 'consecutive').to_dict()['encoding']['tooltip']) == 3


def test_misaligned_counts_are_rejected():
    with pytest.raises(ValueError, match='not aligned'):
        series_score_frame(['1780', '1782'], [2], [.1], 'consecutive')
