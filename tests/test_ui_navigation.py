from ui.navigation import GROUPS, comparison_stage_states, suggested_page


def test_suggested_step_follows_the_comparison():
    assert suggested_page(False, False) == 'Compare'
    assert suggested_page(True, False) == 'Visualizations'
    assert suggested_page(True, True) == 'Results'
    assert suggested_page(False, True) == 'Compare'


def test_comparison_stages_follow_the_running_workflow():
    assert comparison_stage_states(1) == ('Current', 'Upcoming', 'Upcoming', 'Upcoming', 'Upcoming')
    assert comparison_stage_states(3) == ('Complete', 'Complete', 'Current', 'Upcoming', 'Upcoming')
    assert comparison_stage_states(5) == ('Complete', 'Complete', 'Complete', 'Complete', 'Current')


def test_groups_include_every_page_once():
    pages = [page for _, group in GROUPS for page in group]
    assert len(pages) == len(set(pages))
    assert set(pages) == {'Compare', 'Usage search', 'Representations', 'Time series',
                          'Definitions', 'Prompting', 'Evaluation', 'Metrics',
                          'Evidence', 'Visualizations', 'Results', 'Code'}
