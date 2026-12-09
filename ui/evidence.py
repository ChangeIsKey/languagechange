"""Interactive evidence for a two-corpus comparison."""

import numpy as np
import streamlit as st

from ui.comparison_analysis import GROUPS, pair_distances, definition_distances, reference_usages, repeated_scores


def explore(result, load_encoder):
    st.title("Explore comparison evidence")
    st.caption(f"Target: {result['word']} · {result['filenames'][0]} and {result['filenames'][1]}")
    st.subheader("Average pairwise distance (APD)")
    st.write("Average pairwise distance (APD) is the average cosine distance between every analyzed usage in corpus 1 and every analyzed usage in corpus 2.")
    try:
        distances = pair_distances(*(result["embeddings"][group] for group in GROUPS))
        st.metric("APD", f"{distances.mean():.4f}")
        st.caption("This score can reflect differences in topics or corpus composition as well as word meaning.")
    except ValueError as error:
        st.warning(str(error))

    st.divider()
    st.subheader("Repeated balanced sampling")
    st.caption("Samples are drawn from the usages already analyzed, not from all usages in the original corpora. JSD uses the existing cluster labels; clusters are not refitted.")
    with st.form("balanced_sampling"):
        metric = st.selectbox("Metric for sampling", ["APD", "PRT", "JSD"])
        repetitions = st.number_input("Number of repetitions", min_value=1, max_value=500, value=50)
        seed = st.number_input("Random seed", min_value=0, max_value=2**32 - 1, value=42)
        run = st.form_submit_button("Calculate repeated samples")
    if run:
        try:
            frame, n = repeated_scores(result, metric, int(repetitions), int(seed))
            st.session_state["evidence_sampling"] = (metric, int(seed), n, frame)
        except (ValueError, IndexError) as error:
            st.session_state.pop("evidence_sampling", None)
            st.error(f"Could not calculate samples: {error}")
    output = st.session_state.get("evidence_sampling")
    if output and output[0] in {"APD", "PRT", "JSD"}:
        metric, seed, n, frame = output
        values = frame["Score"]
        st.write(f"{metric} · {n} usages per corpus · {len(frame)} repetitions · seed {seed}")
        columns = st.columns(4)
        for column, (name, value) in zip(columns, [("Mean", values.mean()), ("Minimum", values.min()),
                                                    ("Maximum", values.max()), ("Standard deviation", values.std(ddof=0))]):
            column.metric(name, f"{value:.4f}")
        st.dataframe(frame, hide_index=True)
        export = frame.assign(Metric=metric, Seed=seed, Sample_size_per_corpus=n)
        st.download_button("Download sample scores (CSV)", export.to_csv(index=False).encode("utf-8-sig"),
                           "balanced-scores.csv", "text/csv")
        st.caption("Variation reflects these samples, not a confidence interval. Equal-sized groups use the same usages in every repetition.")

    st.divider()
    st.subheader("Explore reference definitions")
    st.write("Enter possible meanings, one per line. The same XL-LEXEME encoder compares each usage with the target word in a 'word: definition' template.")
    st.caption("Distances depend on the model and wording; they are not probabilities or verified sense labels. Review the contexts.")
    with st.form("reference_definitions"):
        text = st.text_area("Reference definitions", placeholder="A financial institution\nThe land beside a river")
        submit = st.form_submit_button("Compare with definitions")
    if submit:
        definitions = [line.strip() for line in text.splitlines() if line.strip()]
        try:
            if len(definitions) > 20:
                raise ValueError("Enter at most 20 definitions.")
            inputs = reference_usages(result["word"], definitions)
            with st.spinner("Encoding reference definitions..."):
                vectors = np.asarray(load_encoder().encode(inputs))
                frame = definition_distances(result, definitions, vectors)
            st.session_state["evidence_definitions"] = (definitions, frame)
        except Exception as error:
            st.session_state.pop("evidence_definitions", None)
            st.error(f"Could not compare definitions: {error}")
    output = st.session_state.get("evidence_definitions")
    if output:
        definitions, frame = output
        for i, definition in enumerate(definitions, 1):
            st.write(f"D{i}: {definition}")
        st.dataframe(frame, hide_index=True)
        export = frame.rename(columns={f"D{i}": f"D{i}: {definition}" for i, definition in enumerate(definitions, 1)})
        st.download_button("Download definition distances (CSV)", export.to_csv(index=False).encode("utf-8-sig"),
                           "definition-distances.csv", "text/csv")
