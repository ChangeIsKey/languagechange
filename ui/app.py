import streamlit as st
import spacy
import torch
import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path
from sklearn.cluster import AgglomerativeClustering

from languagechange.corpora import Line
from languagechange.models.change.metrics import APD, PRT, JSD
from languagechange.models.representation.contextualized import XL_LEXEME
from languagechange.pipeline import CDPipeline
from languagechange.search import SearchTerm
from languagechange.visualization import Visualizer
from ui import workflows, cluster_explorer, evidence, navigation, corpus_inputs
from ui.embedding_progress import ProgressEncoder


@st.cache_resource
def load_language_model(model="en_core_web_sm"):
    return spacy.load(model)


@st.cache_resource
def load_encoder():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return XL_LEXEME(device=device)


def compare_usages(word, first_usages, second_usages, limit, encoder=None):
    groups = {"First text": first_usages, "Second text": second_usages}
    clustering = AgglomerativeClustering(
        n_clusters=None, distance_threshold=0.5, linkage="complete", metric="cosine"
    )
    pipeline = CDPipeline({word: groups}, encoder or load_encoder(), JSD(), clustering, usage_cache_dir=None)
    return pipeline.run_pipeline(n_sampled_usages=limit, random_seed=42)


def find_usages(text, word, nlp):
    search_term = SearchTerm(lemma=word.strip().lower())
    usages = []
    for paragraph in text.splitlines():
        if not paragraph.strip():
            continue
        if len(paragraph) > nlp.max_length:
            raise ValueError("A line is too long to process. Split it into shorter paragraphs and try again.")
        for sentence in nlp(paragraph).sents:
            tokens = [token for token in sentence if not token.is_space]
            line = Line(
                tokens=[token.text for token in tokens],
                lemmas=[token.lemma_.lower() for token in tokens],
            )
            usages.extend(line.search(search_term))
    return usages


def plot_embeddings(result, download_key):
    visualizer = Visualizer(usages=result["sampled"], embeddings=result["embeddings"],
                            cluster_labels=result["labels"], target=result["word"])
    periods = result.get("period_names") or (comparison_corpus_names(result) if "filenames" in result else None)
    time_labels = [periods[key] for key in sorted(periods)] if periods else None
    visualizer.plot_usage_embeddings(plot=False, ncols=2, plot_w=10, random_state=42,
                                     time_labels=time_labels)
    figure = plt.gcf()
    st.pyplot(figure)
    image = workflows.figure_as_svg(figure)
    st.download_button("Download embedding plot (SVG)", image,
                       "usage-embeddings.svg", "image/svg+xml", key=download_key)
    plt.close(figure)


def comparison_corpus_names(result):
    """Use clear, distinct labels even if the input files share a name."""
    return {"First text": f"Corpus 1 · {result['filenames'][0]}",
            "Second text": f"Corpus 2 · {result['filenames'][1]}"}


def configure_table(source, corpus_number, prepared):
    """Preview one structured upload and ask which columns to use."""
    try:
        frame = corpus_inputs.read_table(source.getvalue(), source.name)
    except ValueError as error:
        st.error(str(error))
        return None
    st.write(f"**Corpus {corpus_number}: {source.name}** · {len(frame)} rows")
    with st.expander(f"Preview corpus {corpus_number}"):
        st.dataframe(frame.head(5).astype(str), hide_index=True)
    columns = list(frame.columns)
    def choice(label, options, candidates, key):
        selected = next((name for candidate in candidates for name in options if name.lower() == candidate), options[0])
        return st.selectbox(label, options, index=options.index(selected), key=f"map_{corpus_number}_{key}")
    text_column = choice("Text or context column", columns, ('text', 'context', 'sentence'), 'text')
    optional = ['(none)'] + columns
    date_column = choice("Date column (optional)", optional, ('date', 'time', 'year'), 'date')
    source_column = choice("Source ID column (optional)", optional, ('source_id', 'id', 'source'), 'source')
    offsets_column = choice("Target offsets column", columns, ('offsets',), 'offsets') if prepared else None
    return {'frame': frame, 'text_column': text_column,
            'date_column': None if date_column == '(none)' else date_column,
            'source_column': None if source_column == '(none)' else source_column,
            'offsets_column': offsets_column}


def show_comparison_stages(placeholder, current):
    """Display the current run's real processing stage."""
    cards = []
    for number, ((title, description), state) in enumerate(
        zip(navigation.COMPARISON_STAGES, navigation.comparison_stage_states(current)), start=1
    ):
        cards.append(
            f'<div class="pipeline-stage pipeline-{state.lower()}">'
            f'<span class="pipeline-number">{number}</span>'
            f'<strong>{title}</strong><span>{description}</span>'
            f'<small>{state}</small></div>'
        )
    placeholder.markdown('<div class="pipeline">' + ''.join(cards) + '</div>', unsafe_allow_html=True)


st.set_page_config(page_title="LanguageChange Explorer", page_icon="📚", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
    .block-container {max-width: 1200px; padding-top: 2.5rem; padding-bottom: 4rem;}
    [data-testid="stSidebar"] {border-right: 1px solid #D9E5E1;}
    [data-testid="stSidebar"] h2 {color: #15384B; letter-spacing: -.03em;}
    [data-testid="stSidebar"] .stButton button[kind="secondary"] {color: #40596B;}
    [data-testid="stSidebar"] .stButton button {text-align: left; justify-content: flex-start;}
    [data-testid="stSidebar"] .stButton button:hover {border-color: #137D75; color: #0D625D;}
    [data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #DCE7E3; border-radius: .8rem; padding: 1.1rem;}
    [data-testid="stForm"] {background: #FFFFFF; border: 1px solid #DCE7E3; border-radius: .9rem; padding: 1.5rem;}
    [data-testid="stFileUploaderDropzone"] {border: 1px dashed #A6C9C0; border-radius: .75rem;}
    [data-testid="stExpander"] {border-color: #DCE7E3; border-radius: .65rem;}
    .target-highlight {background: #FFE69A; color: #26323A; border-radius: .2rem; padding: 0 .12rem; font-weight: 700;}
    .context-line {white-space: pre-wrap; margin: .4rem 0; line-height: 1.5;}
    .context-number, .context-label {color: #526D7E;}
    .workspace-label {color: #137D75; font-size: .75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; margin-bottom: .35rem;}
    .workspace-intro {background: #E6F1EC; border: 1px solid #D2E5DD; border-radius: .8rem; padding: .9rem 1.1rem; color: #244A48; margin: .5rem 0 1.2rem;}
    .pipeline {display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .6rem; margin: 1rem 0 1.4rem;}
    .pipeline-stage {display: flex; flex-direction: column; gap: .3rem; padding: .8rem; border: 1px solid #DCE7E3; border-radius: .7rem; background: #fff; color: #516579; font-size: .82rem;}
    .pipeline-stage strong {color: #17364b; font-size: .9rem;}
    .pipeline-stage small {margin-top: auto; font-weight: 600;}
    .pipeline-number {display: inline-flex; align-items: center; justify-content: center; width: 1.7rem; height: 1.7rem; border-radius: 50%; background: #E9F0ED; color: #42645F; font-weight: 700;}
    .pipeline-current {border-color: #137D75; background: #E6F3EE;}
    .pipeline-current .pipeline-number {background: #137D75; color: white;}
    .pipeline-complete small {color: #137D75;}
    .pipeline-upcoming {background: #F7F9F8;}
    @media (max-width: 800px) {.pipeline {grid-template-columns: repeat(2, minmax(0, 1fr));}}
</style>
""", unsafe_allow_html=True)
sidebar_names = {
    "Compare": "Compare corpora",
    "Usage search": "Find word usages",
    "Representations": "Word embeddings",
    "Time series": "Change over time",
    "Definitions": "Generate definitions",
    "Prompting": "Compare two meanings",
    "Evaluation": "Evaluate predictions",
    "Metrics": "Comparison scores",
    "Evidence": "Comparison evidence",
    "Visualizations": "Charts and clusters",
    "Results": "Results and downloads",
    "Code": "Python code",
}
st.session_state.setdefault("navigation", "Compare")
page = st.session_state["navigation"]
if page == "Visualizations" and "comparison" in st.session_state:
    st.session_state["comparison_charts_viewed"] = True
next_page = navigation.suggested_page("comparison" in st.session_state,
                                      st.session_state.get("comparison_charts_viewed", False))
if next_page != page:
    st.markdown(
        f'<style>[data-testid="stSidebar"] .st-key-nav_{next_page} button '
        '{color: #0D625D; border-color: #137D75; background: #E0F2EC; font-weight: 600;}</style>',
        unsafe_allow_html=True,
    )

with st.sidebar:
    st.header("LanguageChange")
    st.caption("A workspace for exploring word meaning")
    st.divider()
    for group_name, pages in navigation.GROUPS:
        st.caption(group_name.upper())
        for item in pages:
            suffix = " · Start here" if item == next_page == "Compare" else " · Next" if item == next_page else ""
            label = ("→ " if item == next_page else "") + sidebar_names[item] + suffix
            st.button(label, key=f"nav_{item}", width="stretch",
                      type="primary" if item == page else "secondary",
                      on_click=lambda target=item: st.session_state.update(navigation=target))
    st.divider()
    if "comparison" in st.session_state:
        st.caption("CURRENT COMPARISON")
        st.write(st.session_state["comparison"]["word"])
        st.caption("Results are available for this session.")
    else:
        st.caption("GETTING STARTED")
        st.caption("Choose two corpora and a word to unlock metrics and results.")

if page == "Compare":
    st.markdown('<div class="workspace-label">Language research workspace</div>', unsafe_allow_html=True)
    st.title("Compare corpora")
    st.write("Explore how a word is used in two corpora.")
    stage_display = st.empty()
    show_comparison_stages(stage_display, 5 if "comparison" in st.session_state else 1)
    st.caption("Choose your inputs below. Finding usages, creating embeddings and calculating the comparison run after you select Compare corpora.")
    source_type = st.radio("Corpus input", workflows.corpus_source_options(comparison=True),
                           horizontal=True, help="Prepared Parquet avoids lemmatizing raw texts.")
    parquet_layout = "Prepared token rows"
    if source_type == "Upload Parquet files":
        parquet_layout = st.radio("Parquet layout", ["Prepared token rows", "Text or usage rows"], horizontal=True,
                                  help="Choose prepared token rows for corpora with token, lemma and ID columns. Text or usage rows are loaded as a table in memory.")
    is_parquet = source_type == "Parquet paths on this computer" or (source_type == "Upload Parquet files" and parquet_layout == "Prepared token rows")
    is_table = source_type in ("Upload JSON/JSONL files", "Upload CSV/TSV files") or (source_type == "Upload Parquet files" and parquet_layout == "Text or usage rows")
    st.subheader("Your corpora")
    first_column, second_column = st.columns(2)
    if source_type == "Parquet paths on this computer":
        first_text = first_column.text_input("Corpus 1 Parquet path", placeholder="/path/to/first.parquet")
        second_text = second_column.text_input("Corpus 2 Parquet path", placeholder="/path/to/second.parquet")
    else:
        extensions = {"Upload Parquet files": ["parquet"], "Upload text files": ["txt"],
                      "Upload JSON/JSONL files": ["json", "jsonl", "ndjson"],
                      "Upload CSV/TSV files": ["csv", "tsv"]}[source_type]
        first_text = first_column.file_uploader("Corpus 1", type=extensions, key=f"first_{source_type}")
        second_text = second_column.file_uploader("Corpus 2", type=extensions, key=f"second_{source_type}")

    prepared = False
    tables = []
    if is_table:
        st.caption("Choose the columns containing text and optional metadata. JSON supports an object, an array of objects, or one object per JSONL line. Tables are loaded in memory.")
        prepared = st.checkbox("Rows are already extracted usages with target offsets", help="Use [start, end] character offsets relative to the selected context. Both files should contain usages of the target word.")
        if prepared:
            st.info("Offsets are validated against each context. Use files prepared for the target word you enter below.")
        for index, source in enumerate((first_text, second_text), start=1):
            tables.append(configure_table(source, index, prepared) if source else None)

    tokenizer = 'spacy'
    model_name = 'en_core_web_sm'
    pos_filter = None
    if not is_parquet and not prepared:
        st.subheader("Prepare the text")
        tokenizer_label = st.radio("Tokenizer", ["spaCy: tokens, lemmas and POS", "NLTK: whitespace tokens"], horizontal=True)
        tokenizer = 'spacy' if tokenizer_label.startswith('spaCy') else 'whitespace'
        if tokenizer == 'spacy':
            model_name = st.text_input("Installed spaCy model", value="en_core_web_sm", help="Use a model for the text's language; it must already be installed on the app's computer.")
            selected_pos = st.selectbox("Part of speech (optional)", ["Any", "NOUN", "VERB", "ADJ", "ADV", "PROPN", "PRON", "ADP", "AUX", "CCONJ", "DET", "INTJ", "NUM", "PART", "SCONJ", "SYM", "PUNCT", "X"], help="Uses the installed model's universal POS tags.")
            pos_filter = None if selected_pos == "Any" else selected_pos
            st.caption("spaCy splits sentences and searches the exact token or lemma. The default model is English.")
        else:
            st.caption("NLTK splits on whitespace and matches exact tokens, including punctuation. It does not create lemmas or POS tags.")
    elif is_parquet:
        st.caption("Prepared Parquet uses existing token and lemma columns; text is not re-tokenized.")
        pos_filter = st.text_input("Existing POS tag filter (optional)", help="Enter an exact tag as stored in each file's pos or pos_tag column; leave blank to search all parts of speech.").strip() or None

    with st.form("comparison_inputs"):
        st.subheader("What would you like to explore?")
        target_word = st.text_input("Word to compare", placeholder="For example, agreeable")
        if is_parquet:
            st.caption("Each prepared Parquet file needs token, lemma and id or sentence_id columns. Search matches plain or pipe-delimited lemmas and exact tokens without case sensitivity.")
        limit = st.number_input("Maximum usages per corpus", min_value=1, max_value=500, value=100,
                                help="A smaller sample runs faster; sampling is repeatable.")
        st.caption("The first analysis may download XL-LEXEME and can take several minutes.")
        submitted = st.form_submit_button("Compare corpora", type="primary")

    if submitted:
        show_comparison_stages(stage_display, 1)
        st.session_state.pop("comparison", None)
        st.session_state.pop("comparison_charts_viewed", None)
        st.session_state.pop("metric_result", None)
        st.session_state.pop("evidence_sampling", None)
        st.session_state.pop("evidence_definitions", None)
        if not first_text or not second_text:
            st.error("Please provide both corpus files.")
        elif is_table and (len(tables) != 2 or any(table is None for table in tables)):
            st.error("Check both uploaded files and select their columns.")
        elif not target_word.strip():
            st.error("Please enter a word to compare.")
        elif len(target_word.strip().split()) != 1:
            st.error("Please enter a single word (a lemma) to compare.")
        else:
            try:
                show_comparison_stages(stage_display, 2)
                with st.spinner("Preparing the selected files and finding usages..."):
                    if source_type == "Parquet paths on this computer":
                        first_usages = workflows.search_parquet_path(first_text, target_word, pos=pos_filter)
                        second_usages = workflows.search_parquet_path(second_text, target_word, pos=pos_filter)
                        filenames = (Path(first_text).name, Path(second_text).name)
                    elif is_parquet:
                        first_usages = workflows.search_parquet(first_text, target_word, pos=pos_filter)
                        second_usages = workflows.search_parquet(second_text, target_word, pos=pos_filter)
                        filenames = (first_text.name, second_text.name)
                    else:
                        nlp = load_language_model(model_name.strip()) if tokenizer == 'spacy' and not prepared else None
                        if is_table:
                            results = [corpus_inputs.usages_from_table(word=target_word, tokenizer=tokenizer, nlp=nlp, pos=pos_filter, **table) for table in tables]
                        else:
                            results = [corpus_inputs.extract_text_file(source.getvalue().decode('utf-8-sig'), target_word, tokenizer, nlp, pos_filter) for source in (first_text, second_text)]
                        first_usages, second_usages = results
                        filenames = (first_text.name, second_text.name)
            except Exception as error:
                st.error(f"Could not search the corpora: {error}")
            else:
                st.write(f"Corpus 1 ({filenames[0]}): {len(first_usages)} usages found")
                st.write(f"Corpus 2 ({filenames[1]}): {len(second_usages)} usages found")
                if not first_usages or not second_usages:
                    st.warning("The word must appear in both corpora to compare them.")
                else:
                    with st.expander("Preview found usages"):
                        for label, usages in (("Corpus 1", first_usages), ("Corpus 2", second_usages)):
                            st.write(f"**{label}**")
                            for usage in usages[:3]:
                                start, end = usage.offsets
                                st.markdown(workflows.highlighted_text(usage.text(), (start, end)), unsafe_allow_html=True)
                                if getattr(usage, 'pos_tag', None):
                                    st.caption(f"Target POS: {usage.pos_tag}")
                    st.caption(f"Analyzing up to {limit} usages per corpus. Please keep this page open.")
                    try:
                        show_comparison_stages(stage_display, 3)
                        with st.spinner("Loading the embedding model; the first run may download it..."):
                            encoder = load_encoder()
                        total = min(len(first_usages), int(limit)) + min(len(second_usages), int(limit))
                        progress = st.progress(0, text=f"Creating embeddings: 0 of {total} usages (0%)")
                        stage = st.empty()

                        def update_embedding_progress(completed, count):
                            percent = int(completed * 100 / count)
                            progress.progress(percent, text=f"Creating embeddings: {completed} of {count} usages ({percent}%)")
                            if completed == count:
                                show_comparison_stages(stage_display, 4)
                                stage.info("Embeddings complete. Calculating clusters and scores...")

                        word = target_word.strip()
                        sampled, embeddings, labels, scores = compare_usages(
                            word, first_usages, second_usages, int(limit),
                            encoder=ProgressEncoder(encoder, total, update_embedding_progress),
                        )
                        stage.empty()
                    except Exception as error:
                        st.error(f"The comparison could not be completed: {error}")
                    else:
                        st.session_state["comparison"] = {
                            "word": word, "counts": (len(first_usages), len(second_usages)),
                            "sampled": sampled[word], "embeddings": embeddings[word],
                            "labels": labels[word], "score": float(scores[word].series[0]),
                            "filenames": filenames,
                            "input_format": source_type,
                            "preparation": ("Existing target offsets" if prepared else
                                            "Existing tokens and lemmas" if is_parquet else
                                            f"spaCy model {model_name.strip()}" if tokenizer == 'spacy' else
                                            "NLTK whitespace tokenizer"),
                            "pos_filter": pos_filter,
                            "previews": [[{'text': u.text(), 'offsets': u.offsets,
                                           'pos_tag': getattr(u, 'pos_tag', None)} for u in group[:3]]
                                         for group in (first_usages, second_usages)],
                        }
                        st.rerun()


    if "comparison" in st.session_state:
        st.success("Comparison complete. Your results are ready.")
        comparison_result = st.session_state["comparison"]
        if "previews" in comparison_result:
            with st.expander("View completed steps and usage preview"):
                st.write(f"**Input:** {comparison_result['input_format']}")
                st.write(f"**Preparation:** {comparison_result['preparation']}")
                if comparison_result.get('pos_filter'):
                    st.write(f"**POS filter:** {comparison_result['pos_filter']}")
                st.write(f"**Usages found:** {comparison_result['counts'][0]} in corpus 1 and {comparison_result['counts'][1]} in corpus 2.")
                st.write("**Embeddings, clusters and scores:** complete for the selected samples.")
                for index, preview in enumerate(comparison_result['previews'], start=1):
                    st.write(f"**Corpus {index}**")
                    for item in preview:
                        st.markdown(workflows.highlighted_text(item['text'], item['offsets']), unsafe_allow_html=True)
                        if item.get('pos_tag'):
                            st.caption(f"Target POS: {item['pos_tag']}")
        results_column, metrics_column, plots_column = st.columns(3)
        results_column.button("View results", type="primary",
                              on_click=lambda: st.session_state.update(navigation="Results"))
        metrics_column.button("Calculate metrics",
                              on_click=lambda: st.session_state.update(navigation="Metrics"))
        plots_column.button("View visualizations",
                            on_click=lambda: st.session_state.update(navigation="Visualizations"))
        st.button("Explore comparison evidence",
                  on_click=lambda: st.session_state.update(navigation="Evidence"))

elif page == "Metrics":
    st.title("Metrics")
    st.write("Explore different ways to measure the distance between usages.")
    comparison = st.session_state.get("comparison")
    series_data = st.session_state.get("series_visualization")
    sources = []
    if comparison is not None:
        sources.append("Two-corpus comparison")
    if series_data is not None:
        sources.append("Time series")
    if not sources:
        st.info("Run a comparison or a time series first to calculate metrics.")
        st.button("Start a comparison", on_click=lambda: st.session_state.update(navigation="Compare"))
    else:
        source = st.radio("Data for metric", sources, horizontal=True) if len(sources) > 1 else sources[0]
        labels = {"Jensen–Shannon distance (JSD)": "JSD", "Average pairwise distance (APD)": "APD", "Prototype distance (PRT)": "PRT"}
        metric_name = st.selectbox("Choose a metric", list(labels))
        metric_key = labels[metric_name]
        descriptions = {
            "JSD": "Compares how usage clusters are distributed across the two periods.",
            "APD": "Averages cosine distances between every pair of usages from the two periods.",
            "PRT": "Measures cosine distance between the average embedding of each period.",
        }
        st.info(descriptions[metric_key])
        if source == "Time series":
            st.caption(f"Time series target: {series_data['word']} · {series_data['source']}")
            modes = ["consecutive", "compare_to_first", "compare_to_last"]
            current_mode = series_data.get("mode", "consecutive")
            mode = st.selectbox("Comparison method", modes, index=modes.index(current_mode) if current_mode in modes else 0,
                                help="Consecutive compares neighboring periods; the other options compare each period to the first or last.")
            if st.button("Calculate metric", type="primary"):
                try:
                    frame = workflows.calculate_series_scores(series_data, metric_key, mode)
                    st.session_state["metric_series_result"] = {"metric": metric_key, "mode": mode, "frame": frame}
                except Exception as error:
                    st.session_state.pop("metric_series_result", None)
                    st.error(f"Could not calculate this metric: {error}")
            output = st.session_state.get("metric_series_result")
            if output and output["metric"] == metric_key and output["mode"] == mode:
                frame = output["frame"]
                st.subheader(f"{metric_name} over time")
                st.altair_chart(workflows.time_series_chart(frame, metric_key, mode))
                st.caption("Hover to see both periods, the score and analyzed sample sizes. Points are connected across gaps even when no data exists between them. Year and date axes show the later period, or the earlier period when comparing to the last.")
                st.dataframe(frame, hide_index=True, column_config={"From": "From period", "To": "To period", "Score": metric_name})
                st.download_button("Download metric chart (SVG)", workflows.time_series_chart_svg(frame, metric_key, mode),
                                   f"{metric_key.lower()}-time-series.svg", "image/svg+xml")
                st.download_button("Download metric scores (CSV)", frame.to_csv(index=False).encode("utf-8-sig"),
                                   f"{metric_key.lower()}-scores.csv", "text/csv")
                st.button("View charts and clusters", on_click=lambda: st.session_state.update(
                    navigation="Visualizations", visualization_source="Time series"))
        else:
            result = comparison
            st.caption(f"Current target: {result['word']} · {result['filenames'][0]} and {result['filenames'][1]}")
            st.caption("This compares two corpora and produces one score. A line over time requires a time series.")
            if st.button("Calculate metric", type="primary"):
                try:
                    vectors = result["embeddings"]
                    if metric_key == "JSD":
                        value = result["score"]
                    elif metric_key == "APD":
                        value = APD().compute_scores(vectors["First text"], vectors["Second text"])
                    elif metric_key == "PRT":
                        value = PRT().compute_scores(vectors["First text"], vectors["Second text"])
                    st.session_state["metric_result"] = (metric_name, float(value), result["word"])
                except Exception as error:
                    st.error(f"Could not calculate this metric: {error}")
            metric_result = st.session_state.get("metric_result")
            if metric_result and metric_result[2] == result["word"] and metric_result[0] == metric_name:
                st.metric(metric_result[0], f"{metric_result[1]:.4f}")
                st.caption("Interpret this value alongside the usage contexts and the number of examples.")
                st.caption("The charts show the usages and clusters from this comparison.")
                charts_column, results_column = st.columns(2)
                charts_column.button("View charts and clusters", type="primary",
                                     on_click=lambda: st.session_state.update(navigation="Visualizations", visualization_source="Text comparison"))
                results_column.button("Results and downloads", on_click=lambda: st.session_state.update(navigation="Results"))

elif page == "Evidence":
    comparison = st.session_state.get("comparison")
    if comparison is None:
        st.title("Explore comparison evidence")
        st.info("Run a two-corpus comparison first to inspect usage pairs, samples and definitions.")
        st.button("Start a comparison", on_click=lambda: st.session_state.update(navigation="Compare"))
    else:
        evidence.explore(comparison, load_encoder)

elif page == "Visualizations":
    st.title("Visualizations")
    st.write("Explore the clusters and the contexts behind them.")
    available = {}
    if "comparison" in st.session_state:
        available["Text comparison"] = st.session_state["comparison"]
    if "series_visualization" in st.session_state:
        available["Time series"] = st.session_state["series_visualization"]
    if not available:
        st.info("Run a comparison or time series first to see its visualizations.")
        st.button("Start a comparison", on_click=lambda: st.session_state.update(navigation="Compare"))
    else:
        selected_source = st.selectbox("Results to visualize", list(available), key="visualization_source")
        result = available[selected_source]
        if selected_source == "Time series":
            st.caption(f"Target: {result['word']} · {result['source']}")
        else:
            st.caption(f"Target: {result['word']} · {result['filenames'][0]} and {result['filenames'][1]}")
        period_names = result.get("period_names", {}) if selected_source == "Time series" else comparison_corpus_names(result)
        rows = [{"Cluster": f"Cluster {int(label)}", "Corpus or period": period_names.get(group, group), "Context": usage.text(), "offsets": usage.offsets}
                for group, usages in result["sampled"].items()
                for usage, label in zip(usages, result["labels"][group])]
        frame = pd.DataFrame(rows)
        st.subheader("Cluster distribution")
        st.caption("Number of analyzed usages in each cluster, separated by text.")
        counts = pd.crosstab(frame["Cluster"], frame["Corpus or period"])
        st.bar_chart(counts, stack=False)
        st.download_button("Download cluster chart (SVG)", workflows.cluster_chart_svg(counts),
                           "cluster-distribution.svg", "image/svg+xml", key="cluster_distribution_svg")
        with st.expander("View chart data"):
            st.dataframe(counts)

        st.subheader("Usage embeddings")
        if len(frame) < 4:
            st.info("At least four usages in total are needed for a useful embedding plot. The cluster distribution above is still available.")
        else:
            try:
                plot_embeddings(result, "visualization_plot_svg")
                st.caption("Each point represents one usage. Colors identify clusters; the projection approximates similarities in two dimensions.")
            except Exception as error:
                st.warning(f"Could not display the embedding plot: {error}")

        cluster_explorer.explore(result, selected_source)
        if selected_source == "Text comparison":
            st.button("View all results and files", on_click=lambda: st.session_state.update(navigation="Results"))
        else:
            st.button("View time-series scores", on_click=lambda: st.session_state.update(navigation="Time series"))

elif page == "Results":
    if "comparison" in st.session_state:
        result = st.session_state["comparison"]
        sampled = result["sampled"]
        labels = result["labels"]
        st.title("Comparison results")
        st.write(f"Exploring **{result['word']}** across {result['filenames'][0]} and {result['filenames'][1]}.")
        summary_columns = st.columns(3)
        summary_columns[0].metric("Jensen–Shannon distance", f"{result['score']:.3f}")
        summary_columns[1].metric("Corpus 1 usages analyzed", len(sampled["First text"]))
        summary_columns[2].metric("Corpus 2 usages analyzed", len(sampled["Second text"]))
        st.caption("A larger distance means the cluster distributions differ more. Inspect the sentences to interpret the result.")
        names = dict(zip(("First text", "Second text"), result["filenames"]))
        corpus_labels = comparison_corpus_names(result)
        for group, count in zip(("First text", "Second text"), result["counts"]):
            st.write(f"{corpus_labels[group]}: {count} usages found; {len(sampled[group])} analyzed")
        if min(result["counts"]) < 2:
            st.info("At least one text has few examples. More usages will make the comparison more useful.")

        st.subheader("Usage visualization")
        if sum(map(len, sampled.values())) < 4:
            st.info("At least four usages in total are needed for a useful visualization.")
        else:
            try:
                plot_embeddings(result, "results_plot_svg")
                st.caption("Each point is a usage; colors show clusters. Positions are a two-dimensional projection.")
            except Exception as error:
                st.warning(f"Could not display the visualization: {error}")

        st.subheader("Contexts by cluster")
        clusters = {}
        rows = []
        for group, usages in sampled.items():
            for usage, label in zip(usages, labels[group]):
                start, end = usage.offsets
                context = usage.text()
                matched = context[start:end]
                source_id = getattr(usage, 'source_id', None)
                pos_tag = getattr(usage, 'pos_tag', None)
                clusters.setdefault(int(label), []).append((group, usage))
                rows.append({"Cluster": int(label), "Text": names[group], "Group": group,
                             "Matched word": matched, "Context": context,
                             "offsets": [int(start), int(end)],
                             "date": str(usage.time) if getattr(usage, 'time', None) is not None else None,
                             "source_id": str(source_id) if source_id is not None else None,
                             "pos_tag": str(pos_tag) if pos_tag is not None else None})
        frame = pd.DataFrame(rows)
        st.write("Number of analyzed usages per cluster and corpus")
        cluster_counts = pd.crosstab(frame["Cluster"], frame["Group"].map(corpus_labels)).rename_axis(columns="Corpus")
        st.dataframe(cluster_counts)
        for label, contexts in sorted(clusters.items()):
            with st.expander(f"Cluster {label} ({len(contexts)} usages)"):
                workflows.show_highlighted_contexts([
                    {"text": usage.text(), "offsets": usage.offsets,
                     "label": corpus_labels[group]}
                    for group, usage in contexts
                ])
        st.subheader("Result files")
        st.write("Preview or download the records generated by this comparison.")
        jsonl = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        with st.expander("View contexts.jsonl"):
            st.code(jsonl, language="json")
        st.download_button("Download contexts.jsonl", jsonl.encode("utf-8"),
                           "contexts.jsonl", "application/x-ndjson")
        st.download_button("Download contexts.csv", frame.to_csv(index=False).encode("utf-8-sig"),
                           "contexts.csv", "text/csv")

    else:
        st.title("Results")
        st.info("Run a comparison first to view its results and generated files.")
        st.button("Start a comparison", on_click=lambda: st.session_state.update(navigation="Compare"))

elif page == "Usage search":
    workflows.usage_search(find_usages, load_language_model)
elif page == "Representations":
    workflows.representations()
elif page == "Time series":
    workflows.time_series(find_usages, load_language_model, load_encoder)
elif page == "Definitions":
    workflows.definitions()
elif page == "Prompting":
    workflows.prompting()
elif page == "Evaluation":
    workflows.evaluation()
else:
    st.title("Code examples")
    st.write("Choose a task to see a copyable Python example.")
    choice = st.selectbox("Choose a code example", ["Search usages", "Compare with the pipeline", "Calculate metrics", "Plot usage clusters", "Read JSONL results"])
    examples = {
        "Search usages": ("Search a pre-tokenized corpus by lemma.", """from languagechange.corpora import LinebyLineCorpus
    from languagechange.search import SearchTerm

    corpus = LinebyLineCorpus("tokens-and-lemmas.txt", feature="lemma", language="en")
    term = SearchTerm(lemma="agreeable")
    usages = corpus.search(term)[str(term)]
    print(len(usages))"""),
        "Compare with the pipeline": ("Pass usage lists grouped by text to the tutorial pipeline.", """from sklearn.cluster import AgglomerativeClustering
    from languagechange.models.change.metrics import JSD
    from languagechange.models.representation.contextualized import XL_LEXEME
    from languagechange.pipeline import CDPipeline

    # first_usages and second_usages are TargetUsage lists.
    data = {"agreeable": {"First text": first_usages, "Second text": second_usages}}
    clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=0.5,
                                         linkage="complete", metric="cosine")
    pipeline = CDPipeline(data, XL_LEXEME(device="cpu"), JSD(), clustering)
    sampled, embeddings, labels, scores = pipeline.run_pipeline(n_sampled_usages=100, random_seed=42)
    print(scores["agreeable"].series)"""),
        "Calculate metrics": ("Compare two arrays of usage embeddings.", """from languagechange.models.change.metrics import APD, PRT, JSD

    # first_embeddings and second_embeddings are 2D NumPy arrays.
    print("APD:", APD().compute_scores(first_embeddings, second_embeddings))
    print("PRT:", PRT().compute_scores(first_embeddings, second_embeddings))
    # first_labels and second_labels are cluster-label arrays for the same usages.
    print("JSD:", JSD().compute_scores_from_labels(first_labels, second_labels))"""),
        "Plot usage clusters": ("Plot the embeddings and cluster labels returned by the pipeline.", """from languagechange.visualization import Visualizer

    # sampled, embeddings and labels are returned by pipeline.run_pipeline().
    word = "agreeable"
    visualizer = Visualizer(usages=sampled[word], embeddings=embeddings[word],
                            cluster_labels=labels[word], target=word)
    visualizer.plot_usage_embeddings()"""),
        "Read JSONL results": ("Read a downloaded contexts.jsonl file one record at a time.", """import json

    with open("contexts.jsonl", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            print(record["Group"], record["Context"])"""),
    }
    description, snippet = examples[choice]
    st.caption(description)
    snippet = "\n".join(line[4:] if line.startswith("    ") else line
                        for line in snippet.splitlines())
    st.code(snippet, language="python")
