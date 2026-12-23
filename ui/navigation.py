"""Sidebar organization and suggested steps for the current comparison."""

GROUPS = (
    ("Get started", ("Compare", "Usage search")),
    ("Explore change", ("Time series", "Representations")),
    ("Understand results", ("Metrics", "Evidence", "Visualizations")),
    ("More tools", ("Definitions", "Prompting", "Evaluation")),
    ("Save and reuse", ("Results", "Code")),
)

COMPARISON_STAGES = (
    ("Prepare data", "Choose files and preprocessing"),
    ("Find usages", "Search and sample your word"),
    ("Create embeddings", "Encode the selected usages"),
    ("Compare usages", "Calculate clusters and a score"),
    ("Explore results", "Read passages and view charts"),
)


def comparison_stage_states(current):
    """Describe the current stage without claiming later stages have run."""
    if not 1 <= current <= len(COMPARISON_STAGES):
        raise ValueError("Invalid comparison stage")
    return tuple("Complete" if i < current else "Current" if i == current else "Upcoming"
                 for i in range(1, len(COMPARISON_STAGES) + 1))


def suggested_page(has_comparison, charts_viewed):
    if not has_comparison:
        return "Compare"
    return "Results" if charts_viewed else "Visualizations"
