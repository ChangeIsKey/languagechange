"""Additional, independent workflows for the Streamlit interface."""

import io
import html
import hashlib
import json
import os
import re
import shutil
import tempfile
import textwrap
import zipfile
from pathlib import Path
from numbers import Integral
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from matplotlib import rc_context
from matplotlib.figure import Figure


def local_paths_enabled():
    """Allow server-local file selection only when enabled by the operator."""
    return os.environ.get("LANGUAGECHANGE_LOCAL_PATHS", "true").strip().lower() in {"1", "true", "yes", "on"}


def corpus_source_options(comparison=False):
    """Offer server-local paths only for configurations that allow them."""
    options = ["Upload Parquet files", "Upload text files", "Upload JSON/JSONL files", "Upload CSV/TSV files"] if comparison else ["Upload file"]
    if local_paths_enabled():
        options.insert(1, "Parquet paths on this computer" if comparison else "Parquet path on this computer")
    return options


def figure_as_svg(figure):
    """Serialize a Matplotlib figure as SVG with selectable text."""
    output = io.BytesIO()
    with rc_context({"svg.fonttype": "none"}):
        figure.savefig(output, format="svg", bbox_inches="tight")
    return output.getvalue()


def cluster_chart_svg(counts):
    """Create an SVG grouped bar chart from the displayed cluster counts."""
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    ax = figure.subplots()
    counts.plot.bar(ax=ax, rot=0)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Analyzed usages")
    ax.legend(title="Corpus or period")
    return figure_as_svg(figure)


METRIC_LABELS = {
    "JSD": "Jensen–Shannon distance (JSD)",
    "APD": "Average pairwise distance (APD)",
    "PRT": "Prototype distance (PRT)",
}


def time_series_chart_data(frame, mode):
    """Select the period represented by each score without inventing points."""
    data = frame.copy()
    first = data["From"].astype(str)
    second = data["To"].astype(str)
    year_data = first.str.fullmatch(r"\d{4}").all() and second.str.fullmatch(r"\d{4}").all()
    if year_data:
        data["Year"] = (first if mode == "compare_to_last" else second).astype(int)
    else:
        def exact_date(value):
            try:
                return date.fromisoformat(value) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) else None
            except ValueError:
                return None
        all_dates = [exact_date(value) for value in list(first) + list(second)]
        if all(all_dates):
            data["Date"] = first if mode == "compare_to_last" else second
        else:
            data["Comparison"] = first + " → " + second
    data["Order"] = np.arange(len(data))
    return data, bool(year_data)


def time_series_chart(frame, metric, mode):
    data, year_data = time_series_chart_data(frame, mode)
    x = (alt.X("Year:Q", title="Year", scale=alt.Scale(zero=False), axis=alt.Axis(format="d"))
         if year_data else alt.X("Date:T", title="Date", axis=alt.Axis(format="%Y-%m-%d"))
         if "Date" in data else
         alt.X("Comparison:N", title="Period comparison", sort=alt.SortField(field="Order", order="ascending")))
    tooltip = [alt.Tooltip("From:N", title="From"), alt.Tooltip("To:N", title="To"),
               alt.Tooltip("Score:Q", title=METRIC_LABELS[metric], format=".4f")]
    if {"From samples", "To samples"}.issubset(data.columns):
        tooltip.extend([alt.Tooltip("From samples:Q", title="From: analyzed usages", format="d"),
                        alt.Tooltip("To samples:Q", title="To: analyzed usages", format="d")])
    return alt.Chart(data).mark_line(point=True).encode(
        x=x, y=alt.Y("Score:Q", title=METRIC_LABELS[metric], scale=alt.Scale(zero=False)),
        tooltip=tooltip,
    )


def time_series_chart_svg(frame, metric, mode="consecutive"):
    """Create an SVG using the same data and axis convention as the chart."""
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    ax = figure.subplots()
    data, year_data = time_series_chart_data(frame, mode)
    has_dates = "Date" in data
    positions = (data["Year"].to_numpy() if year_data else
                 [date.fromisoformat(value) for value in data["Date"]] if has_dates else np.arange(len(data)))
    # Put each full period name on its own line instead of rotating a long
    # filename pair across the figure. Wrap long names without losing text.
    labels = (data["Year"].astype(str) if year_data else data["Date"] if has_dates else
              [f"{textwrap.fill(str(start), width=28)}\n→\n{textwrap.fill(str(end), width=28)}"
               for start, end in zip(data["From"], data["To"])])
    ax.plot(positions, data["Score"].to_numpy(), marker="o")
    ax.set_xticks(positions, labels, rotation=0, ha="center", fontsize=9 if not year_data else 10)
    ax.set_xlabel("Year" if year_data else "Date" if has_dates else "Period comparison")
    ax.set_ylabel(METRIC_LABELS[metric])
    return figure_as_svg(figure)


def series_score_frame(periods, counts, values, mode):
    """Associate every score with both period labels and analyzed sample sizes."""
    n = len(periods)
    if len(counts) != n or len(values) != max(0, n - 1):
        raise ValueError("The periods, sample sizes and scores are not aligned.")
    if mode == "consecutive":
        indices = [(i, i + 1) for i in range(n - 1)]
    elif mode == "compare_to_first":
        indices = [(0, i) for i in range(1, n)]
    elif mode == "compare_to_last":
        indices = [(i, n - 1) for i in range(n - 1)]
    else:
        raise ValueError("Unknown comparison method.")
    return pd.DataFrame([{"From": periods[i], "To": periods[j], "Score": float(score),
                          "From samples": int(counts[i]), "To samples": int(counts[j])}
                         for (i, j), score in zip(indices, values)])


def calculate_series_scores(result, metric, mode):
    """Recalculate a metric on the aligned embeddings from a time series."""
    from languagechange.models.change.metrics import APD, JSD, PRT
    from languagechange.models.change.timeseries import TimeSeries
    from sklearn.cluster import AgglomerativeClustering
    keys = sorted(result["embeddings"])
    periods = [result["period_names"][key] for key in keys]
    if len(periods) < 2:
        raise ValueError("At least two periods are needed.")
    clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=.5,
                                        linkage="complete", metric="cosine")
    values, _ = TimeSeries().compute(
        [result["embeddings"][key] for key in keys],
        change_metric={"APD": APD, "PRT": PRT, "JSD": JSD}[metric](),
        timeseries_type=mode, clustering_algorithm=clustering,
    )
    counts = [len(result["embeddings"][key]) for key in keys]
    return series_score_frame(periods, counts, values, mode)


def create_series_bundle(result):
    """Store periods, contexts and aligned numeric arrays in a portable ZIP."""
    keys = sorted(result["sampled"])
    manifest = {"version": 1, "word": result["word"], "source": result["source"],
                "model": result.get("model", "unknown"), "periods": []}
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key in keys:
            usages = result["sampled"][key]
            manifest["periods"].append({"key": key, "name": result["period_names"][key],
                                        "usages": [{"text": u.text(), "offsets": list(u.offsets),
                                                    "time": str(u.time) if u.time is not None else None}
                                                   for u in usages]})
            buffer = io.BytesIO()
            np.save(buffer, np.asarray(result["embeddings"][key]), allow_pickle=False)
            archive.writestr(f"embeddings/{key}.npy", buffer.getvalue())
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
    return output.getvalue()


def load_series_bundle(data):
    """Validate a bundle before reconstructing aligned usages and arrays."""
    from languagechange.usages import TargetUsage, TargetUsageList

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len({item.filename for item in infos}) != len(infos):
                raise ValueError("The bundle contains duplicate files.")
            if sum(item.file_size for item in infos) > 200 * 1024 * 1024:
                raise ValueError("The uncompressed bundle exceeds 200 MB.")
            info = archive.getinfo("manifest.json")
            if info.file_size > 20 * 1024 * 1024:
                raise ValueError("The bundle manifest is too large.")
            manifest = json.loads(archive.read(info))
            if not isinstance(manifest, dict) or manifest.get("version") != 1:
                raise ValueError("Unsupported bundle format.")
            periods = manifest.get("periods")
            word = manifest.get("word")
            if not isinstance(word, str) or not word.strip() or not isinstance(periods, list) or not 2 <= len(periods) <= 1000:
                raise ValueError("The bundle needs a target word and 2–1000 periods.")
            sampled, embeddings, names = {}, {}, {}
            dimension = None
            for i, period in enumerate(periods):
                key = f"{i:04d}"
                if not isinstance(period, dict) or period.get("key") != key or not isinstance(period.get("name"), str):
                    raise ValueError("Period keys or labels are invalid.")
                records = period.get("usages")
                if not isinstance(records, list) or not records:
                    raise ValueError("Every period needs at least one usage.")
                array_file = archive.getinfo(f"embeddings/{key}.npy")
                if array_file.file_size > 64 * 1024 * 1024:
                    raise ValueError("An embedding array exceeds 64 MB.")
                vectors = np.load(io.BytesIO(archive.read(array_file)), allow_pickle=False)
                if (not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or
                    vectors.shape[0] != len(records) or vectors.shape[1] == 0 or
                    not np.issubdtype(vectors.dtype, np.floating) or not np.isfinite(vectors).all() or
                    np.any(np.linalg.norm(vectors, axis=1) == 0)):
                    raise ValueError("Embeddings must be finite nonzero vectors aligned with the contexts.")
                if dimension is not None and vectors.shape[1] != dimension:
                    raise ValueError("Embedding dimensions differ between periods.")
                dimension = vectors.shape[1]
                usages = TargetUsageList()
                for record in records:
                    if not isinstance(record, dict):
                        raise ValueError("Usage records must be JSON objects.")
                    text, offsets, time = record.get("text"), record.get("offsets"), record.get("time")
                    if (not isinstance(text, str) or not isinstance(offsets, list) or len(offsets) != 2 or
                        not all(type(x) is int for x in offsets) or not 0 <= offsets[0] < offsets[1] <= len(text) or
                        not (time is None or isinstance(time, str))):
                        raise ValueError("A usage has invalid text, offsets, or date.")
                    usages.append(TargetUsage(text, offsets, time=time))
                sampled[key], embeddings[key], names[key] = usages, vectors, period["name"]
            expected = {"manifest.json"} | {f"embeddings/{key}.npy" for key in sampled}
            if {item.filename for item in infos} != expected:
                raise ValueError("The bundle contains unexpected files.")
            return {"word": word, "source": str(manifest.get("source", "Saved bundle")),
                    "model": str(manifest.get("model", "unknown")), "sampled": sampled,
                    "embeddings": embeddings, "period_names": names}
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, UnicodeDecodeError, OSError, EOFError) as error:
        raise ValueError(f"Invalid time-series bundle: {error}") from error


def search_parquet_path(path, word, pos=None):
    """Search plain or pipe-delimited lemmas and exact surface tokens."""
    import pyarrow.parquet as pq
    from languagechange.corpora import ParquetCorpus
    from languagechange.search import SearchTerm
    from languagechange.usages import TargetUsageList

    path = Path(path).expanduser()
    if not path.is_file() or path.suffix.lower() != ".parquet":
        raise ValueError("Enter a path to an existing .parquet file on the app's computer.")
    schema = pq.ParquetFile(path).schema_arrow
    missing = {"token", "lemma"}.difference(schema.names)
    if missing:
        raise ValueError("Parquet file is missing required columns: " + ", ".join(sorted(missing)))
    id_column = "id" if "id" in schema.names else "sentence_id" if "sentence_id" in schema.names else None
    if id_column is None:
        raise ValueError("Parquet file needs an id or sentence_id column to group tokens into contexts.")
    target = word.strip()
    if not target:
        raise ValueError("Enter a word to search for.")
    column_names = {"id": id_column}
    if pos:
        pos_column = "pos_tag" if "pos_tag" in schema.names else "pos" if "pos" in schema.names else None
        if not pos_column:
            raise ValueError("POS filtering needs a pos or pos_tag column in each Parquet file.")
        column_names["pos_tag"] = pos_column
    corpus = ParquetCorpus(str(path), column_names=column_names)
    escaped = re.escape(target)
    # Match the entire plain lemma or a complete entry in |lemma|lemma| fields.
    lemma_pattern = rf"(?i)\s*(?:{escaped}|\|(?:[^|]*\|)*\s*{escaped}\s*\|(?:[^|]*\|)*)\s*"
    pos_filter = {"pos_tag": rf"(?i){re.escape(pos.strip())}"} if pos else {}
    lemma_term = SearchTerm(lemma=lemma_pattern, regex=True, **pos_filter)
    token_term = SearchTerm(token=rf"(?i){escaped}", regex=True, **pos_filter)
    # One search gives each matching row one target, even when both features match.
    matches = corpus.search([token_term, lemma_term])
    return TargetUsageList([*matches.get(str(lemma_term), []),
                            *matches.get(str(token_term), [])])


def search_parquet(data, word, pos=None):
    """Search an upload using a temporary file and bounded copying."""
    source = io.BytesIO(data) if isinstance(data, bytes) else data
    with tempfile.TemporaryDirectory(prefix="languagechange-corpus-") as directory:
        path = Path(directory) / "corpus.parquet"
        source.seek(0)
        with path.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        return search_parquet_path(path, word, pos=pos)


def search_uploaded_corpus(source, word, find_usages, load_nlp):
    """Search a prepared Parquet upload or a small raw text upload."""
    from languagechange.usages import TargetUsageList
    if source.name.lower().endswith(".parquet"):
        return search_parquet(source, word)
    return TargetUsageList(find_usages(source.getvalue().decode("utf-8-sig"), word, load_nlp()))


def parse_year_intervals(value):
    """Parse non-overlapping inclusive YYYY-YYYY intervals."""
    intervals = []
    for part in value.split(","):
        match = re.fullmatch(r"\s*(\d{4})\s*-\s*(\d{4})\s*", part)
        if not match:
            raise ValueError("Enter intervals such as 1780-1781, 1782-1784.")
        start, end = map(int, match.groups())
        if start > end:
            raise ValueError("Each interval must start no later than it ends.")
        intervals.append((start, end))
    intervals.sort()
    if any(current[0] <= previous[1] for previous, current in zip(intervals, intervals[1:])):
        raise ValueError("Year intervals must not overlap.")
    return intervals


def group_usages(usages, grouping, intervals=None):
    if grouping == "All usages":
        return {"All usages": usages}
    dates = [str(u.time) if u.time is not None else "" for u in usages]
    if not all(d and d.lower() not in {"none", "nan", "nat"} for d in dates):
        raise ValueError("Every matching usage needs a date for date grouping.")
    if grouping in {"Year", "Year intervals"}:
        from languagechange.utils import _parse_year
        try:
            for usage in usages:
                _parse_year(usage.time)
        except (ValueError, TypeError) as error:
            raise ValueError("Every matching usage needs a valid date for year grouping.") from error
    if grouping == "Year":
        groups = usages.group_by_time(use_year=True)
    elif grouping == "Exact date":
        groups = usages.group_by_time(use_year=False)
    else:
        groups = usages.group_by_interval(list(intervals), use_year=True)
    return {str(key): group for key, group in groups.items()}


def open_grouped_time_series(word, name, grouping, ordered):
    st.session_state["dated_usage_groups"] = {
        "word": word, "source": name, "grouping": grouping, "groups": dict(ordered),
    }
    st.session_state["series_source"] = "Grouped usages from search"
    st.session_state["navigation"] = "Time series"


def highlighted_text(text, offsets):
    """Escape the context and highlight only the recorded target span."""
    if not isinstance(text, str):
        return html.escape(str(text))
    if (not isinstance(offsets, (list, tuple, np.ndarray)) or len(offsets) != 2 or
        not all(isinstance(value, Integral) for value in offsets)):
        return html.escape(text)
    start, end = map(int, offsets)
    if not 0 <= start < end <= len(text):
        return html.escape(text)
    return (html.escape(text[:start]) + '<mark class="target-highlight">' +
            html.escape(text[start:end]) + '</mark>' + html.escape(text[end:]))


def show_highlighted_contexts(records):
    """Display contexts and labels while keeping all corpus content escaped."""
    items = []
    for number, record in enumerate(records, start=1):
        label = html.escape(str(record.get("label", "")))
        label_html = f'<span class="context-label">{label}</span> ' if label else ""
        context = highlighted_text(record["text"], record.get("offsets"))
        items.append(f'<div class="context-line"><span class="context-number">{number}.</span> {label_html}{context}</div>')
    if items:
        st.markdown("\n".join(items), unsafe_allow_html=True)


def show_records(frame, stem):
    labels = {
        "offsets": "Target character positions", "time": "Usage date",
        "source": "Source corpus", "lemma": "Target lemma", "group": "Date group",
        "period": "Period", "cluster": "Cluster", "Targets": "Target word",
        "Generated_Definition": "Generated definition", "durel": "DURel score (1–4)",
        "From": "Earlier / source period", "To": "Later / comparison period",
        "Score": "Metric score", "word": "Target word", "gold": "Gold score",
        "prediction": "Predicted score",
    }
    column_config = {key: st.column_config.Column(label) for key, label in labels.items() if key in frame.columns}
    context_column = "text" if {"text", "offsets"}.issubset(frame.columns) else None
    definition_context = {"Context", "Targets"}.issubset(frame.columns)
    if context_column or definition_context:
        context_column = context_column or "Context"
        display = frame.drop(columns=[context_column]).copy()
        display.insert(0, "Context #", np.arange(1, len(display) + 1))
        st.dataframe(display, hide_index=True, column_config=column_config)
        records = []
        for _, row in frame.iterrows():
            text = row[context_column]
            if definition_context:
                target = str(row["Targets"])
                match = re.search(r"(?<!\w)" + re.escape(target) + r"(?!\w)", str(text), re.IGNORECASE) if target else None
                offsets = (match.start(), match.end()) if match else None
            else:
                offsets = row["offsets"]
            label = row.get("group", row.get("period", ""))
            records.append({"text": text, "offsets": offsets, "label": label})
        st.caption("Matched target words are highlighted below. Context numbers match the table.")
        show_highlighted_contexts(records)
    else:
        st.dataframe(frame, hide_index=True, column_config=column_config)
    records = frame.to_json(orient="records", lines=True, force_ascii=False)
    with st.expander(f"View {stem}.jsonl"):
        st.code(records, language="json")
    st.download_button("Download JSONL", records.encode("utf-8"), f"{stem}.jsonl", "application/x-ndjson", key=f"{stem}_jsonl")
    st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8-sig"), f"{stem}.csv", "text/csv", key=f"{stem}_csv")


def usage_search(find_usages, load_nlp):
    st.title("Corpus and usage search")
    st.write("Search a text or token-level Parquet corpus for a lemma, then group and sample the matching contexts.")
    st.caption("Text: English UTF-8. Parquet: one token per row with token, lemma and id or sentence_id; date is needed for grouping. Search matches plain or pipe-delimited lemmas and exact tokens without case sensitivity.")
    with st.expander("View library code"):
        st.caption("This basic library example uses exact lemma matching; the UI also searches pipe-delimited lemmas and surface tokens.")
        st.code('from languagechange.corpora import ParquetCorpus\nfrom languagechange.search import SearchTerm\n\ncorpus = ParquetCorpus("corpus.parquet")\nterm = SearchTerm(lemma="bank")\nusages = corpus.search(term).get(str(term), [])\nif usages:\n    by_year = usages.group_by_time(use_year=True)\n    sample = usages.sample_per_time(n_samples=10, random_seed=42)', language="python")
    source_type = st.radio("Corpus source", corpus_source_options(), horizontal=True)
    with st.form("usage_search"):
        source = (st.file_uploader("Corpus file", type=["txt", "parquet"]) if source_type == "Upload file"
                  else st.text_input("Parquet path", placeholder="/path/to/corpus.parquet"))
        word = st.text_input("Target lemma", placeholder="bank")
        submit = st.form_submit_button("Find usages", type="primary")
    if submit:
        st.session_state.pop("usage_search_result", None)
        st.session_state.pop("dated_usage_groups", None)
        if not source or len(word.strip().split()) != 1:
            st.error("Upload a text or Parquet file and enter one target lemma.")
        else:
            try:
                with st.spinner("Searching the text..."):
                    if source_type == "Parquet path on this computer":
                        usages = search_parquet_path(source, word)
                        source_name = source
                    else:
                        usages = search_uploaded_corpus(source, word, find_usages, load_nlp)
                        source_name = source.name
                st.session_state["usage_search_result"] = (source_name, word.strip(), usages)
            except Exception as error:
                st.error(f"Could not search the corpus: {error}")
    if "usage_search_result" in st.session_state:
        name, word, usages = st.session_state["usage_search_result"]
        st.metric("Usages found", len(usages))
        if usages:
            st.subheader("Group and sample")
            grouping = st.selectbox("Group by", ["All usages", "Year", "Exact date", "Year intervals"])
            interval_text = ""
            if grouping == "Year intervals":
                interval_text = st.text_input("Inclusive year intervals", placeholder="1780-1781, 1782-1784")
            sampling_options = ["No sampling", "Random sample"]
            if grouping != "All usages":
                sampling_options.append("Sample per group")
            sampling = st.selectbox("Sampling", sampling_options)
            sample_size = 0
            if sampling != "No sampling":
                sample_size = st.number_input("Maximum usages", min_value=1, value=10,
                                               help="For per-group sampling, this limit applies to each group.")
            try:
                intervals = parse_year_intervals(interval_text) if grouping == "Year intervals" else None
                selected = usages.sample(int(sample_size), random_seed=42) if sampling == "Random sample" else usages
                groups = group_usages(selected, grouping, intervals)
                if sampling == "Sample per group":
                    groups = {key: group.sample(int(sample_size), random_seed=42) for key, group in groups.items()}
                count = sum(len(group) for group in groups.values())
                st.write(f"Showing {count} usages across {len(groups)} groups.")
                if grouping == "Year intervals" and sum(len(group) for group in group_usages(usages, grouping, intervals).values()) < len(usages):
                    st.info("Some usages fall outside the selected intervals and are excluded.")
                if groups:
                    summary = pd.DataFrame([{"Date group": key, "Number of usages": len(group)} for key, group in groups.items()])
                    st.dataframe(summary, hide_index=True)
                    rows = [{"text": u.text(), "offsets": list(u.offsets),
                             "time": str(u.time) if u.time is not None else None,
                             "source": name, "lemma": word, "group": key}
                            for key, group in groups.items() for u in group]
                    if rows:
                        show_records(pd.DataFrame(rows), "usages")
                    if grouping != "All usages" and len(groups) >= 2:
                        try:
                            if grouping == "Exact date":
                                ordered = sorted(groups.items(), key=lambda item: pd.to_datetime(item[0]))
                            else:
                                ordered = sorted(groups.items(), key=lambda item: int(item[0][:4]))
                            st.button("Use these groups in Time series", type="primary",
                                      on_click=open_grouped_time_series, args=(word, name, grouping, ordered))
                        except (ValueError, TypeError) as error:
                            st.error(f"Could not order groups by date: {error}")
                    elif grouping != "All usages":
                        st.info("At least two nonempty date groups are needed for a time series.")
                else:
                    st.info("No usages fall within these groups.")
            except (ValueError, TypeError, AttributeError) as error:
                st.warning(str(error))
        else:
            st.info("No usages found. Try another lemma or text.")


def representations():
    st.title("Usage representations")
    st.write("Inspect the XL-LEXEME vectors from the current two-text comparison.")
    with st.expander("View library code"):
        st.code('from languagechange.models.representation.contextualized import XL_LEXEME\n\n# usages is a list of LanguageChange TargetUsage objects.\nmodel = XL_LEXEME(device="cpu")\nembeddings = model.encode(usages)', language="python")
    result = st.session_state.get("comparison")
    if result is None:
        st.info("Run a comparison first to generate usage embeddings.")
        return
    arrays = result["embeddings"]
    groups = ["First text", "Second text"]
    st.caption("Each row corresponds to an analyzed usage, in the order shown below. These are contextual embeddings, not static word vectors.")
    group = st.selectbox("Corpus", groups, format_func=lambda x: f"Corpus {groups.index(x) + 1} · {result['filenames'][groups.index(x)]}")
    vectors = np.asarray(arrays[group])
    st.metric("Embedding dimensions", vectors.shape[1])
    contexts = result["sampled"][group]
    index = st.selectbox("Usage", range(len(contexts)), format_func=lambda i: f"Usage {i + 1}")
    show_highlighted_contexts([{"text": contexts[index].text(), "offsets": contexts[index].offsets}])
    st.dataframe(pd.DataFrame({"Embedding dimension": np.arange(len(vectors[index])), "Embedding value": vectors[index]}), hide_index=True)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, first_text=arrays[groups[0]], second_text=arrays[groups[1]])
    st.download_button("Download embeddings (.npz)", buffer.getvalue(), "embeddings.npz", "application/octet-stream")
    st.caption("The arrays are named first_text and second_text and align with the analyzed contexts in Results.")


def time_series(find_usages, load_nlp, load_encoder):
    from languagechange.models.change.metrics import APD, JSD, PRT
    from languagechange.models.change.timeseries import TimeSeries
    from languagechange.pipeline import CDPipeline
    from sklearn.cluster import AgglomerativeClustering

    st.title("Time series")
    st.write("Compare two or more periods from uploaded texts or grouped corpus usages.")
    with st.expander("View library code"):
        st.code('from languagechange.models.change.metrics import APD\nfrom languagechange.models.change.timeseries import TimeSeries\n\n# embeddings_by_period is an ordered list of 2D NumPy arrays.\nseries = TimeSeries(embeddings_by_period, change_metric=APD(),\n                    timeseries_type="consecutive", time_labels=periods)\nprint(series.series)', language="python")
    source_type = st.radio("Data source", ["Uploaded corpora", "Grouped usages from search", "Saved analysis bundle"], horizontal=True, key="series_source")
    grouped_source = st.session_state.get("dated_usage_groups")
    if source_type == "Grouped usages from search":
        if not grouped_source:
            st.info("In Usage search, group dated matches into at least two groups and select ‘Use these groups in Time series’.")
            return
        st.caption(f"{grouped_source['source']} · {grouped_source['word']} · {grouped_source['grouping']}")
        st.write("Period order:", " → ".join(grouped_source["groups"]))
    elif source_type == "Uploaded corpora":
        st.caption("Upload two or more prepared Parquet files or English UTF-8 texts in chronological order; each file represents one period. To select dates within one corpus, use Find word usages first.")
    else:
        st.caption("Reload a bundle created by this app. Its embeddings and contexts are reused without re-encoding; model provenance in uploaded files is not verified.")
    files = (st.file_uploader("Period corpora, in chronological order", type=["txt", "parquet"],
                              accept_multiple_files=True, key="series_period_files")
             if source_type == "Uploaded corpora" else [])
    bundle = (st.file_uploader("Saved analysis bundle", type="zip", key="series_bundle")
              if source_type == "Saved analysis bundle" else None)
    saved = None
    available = []
    if source_type == "Grouped usages from search":
        available = list(grouped_source["groups"])
    elif source_type == "Uploaded corpora":
        available = [file.name for file in files]
    elif bundle is not None:
        try:
            saved = load_series_bundle(bundle.getvalue())
            available = [saved["period_names"][key] for key in sorted(saved["sampled"])]
        except Exception as error:
            st.error(f"Could not read the analysis bundle: {error}")
    # Keep the original order, even when users choose the items in another order.
    selection_id = hashlib.sha256(json.dumps([source_type, available], ensure_ascii=False).encode()).hexdigest()[:16]
    if available:
        st.write("Available dates or periods:", " → ".join(map(str, available)))
        indices = list(range(len(available)))
        def period_label(index):
            name = str(available[index])
            if source_type == "Grouped usages from search":
                return f"{name} · {len(grouped_source['groups'][available[index]])} usages"
            if source_type == "Saved analysis bundle":
                key = sorted(saved["sampled"])[index]
                return f"{name} · {len(saved['sampled'][key])} usages"
            return name
        chosen = st.multiselect("Select dates or periods to calculate", indices, default=indices,
                                format_func=period_label,
                                key=f"series_selected_periods_{selection_id}")
        selected_indices = [index for index in indices if index in chosen]
        st.caption("Choose at least two. The calculation follows the displayed chronological order; changing the selection requires recalculation.")
    else:
        selected_indices = []
        st.info("Add period files, a saved analysis, or dated groups from Find word usages to choose dates.")
    with st.form("time_series_inputs"):
        word = st.text_input("Target lemma", key="series_word") if source_type == "Uploaded corpora" else (grouped_source["word"] if source_type == "Grouped usages from search" else "")
        metric = st.selectbox("Metric", ["APD", "PRT", "JSD"])
        mode = st.selectbox("Comparison", ["consecutive", "compare_to_first", "compare_to_last"])
        limit = st.number_input("Maximum usages per period", 1, 500, 100, key="series_limit",
                                help="If a selected group is larger, it is sampled again using seed 42.") if source_type != "Saved analysis bundle" else None
        submit = st.form_submit_button("Calculate time series", type="primary")
    if submit:
        if len(selected_indices) < 2:
            st.error("Select at least two available dates or periods before calculating.")
        elif source_type == "Uploaded corpora" and len(word.strip().split()) != 1:
            st.error("Enter one target lemma.")
        else:
            try:
                with st.spinner("Preparing the time series..."):
                    algorithm = AgglomerativeClustering(n_clusters=None, distance_threshold=.5, linkage="complete", metric="cosine")
                    measure = {"APD": APD, "PRT": PRT, "JSD": JSD}[metric]()
                    if source_type == "Saved analysis bundle":
                        term = saved["word"]
                        saved_keys = sorted(saved["sampled"])
                        keys = [saved_keys[index] for index in selected_indices]
                        groups = {key: saved["sampled"][key] for key in keys}
                        sampled = {term: groups}
                        embeddings = {term: {key: saved["embeddings"][key] for key in keys}}
                        periods = [saved["period_names"][key] for key in sorted(groups)]
                        series = TimeSeries()
                        values, _, group_labels = series.compute(
                            [embeddings[term][key] for key in sorted(groups)], change_metric=measure,
                            timeseries_type=mode, clustering_algorithm=algorithm, return_labels=True)
                        labels = {term: dict(zip(sorted(groups), group_labels))} if group_labels is not None else {term: {}}
                        source_label, model_name = saved["source"], saved["model"]
                    else:
                        term = word.strip()
                        source_label = grouped_source["source"] if source_type == "Grouped usages from search" else "Uploaded corpora"
                        model_name = "pierluigic/xl-lexeme"
                        if source_type == "Uploaded corpora":
                            selected_files = [files[index] for index in selected_indices]
                            periods = [f.name for f in selected_files]
                            group_lists = [search_uploaded_corpus(f, term, find_usages, load_nlp) for f in selected_files]
                            missing = [name for name, usages in zip(periods, group_lists) if not usages]
                            if missing:
                                raise ValueError("No matches in: " + ", ".join(missing))
                        else:
                            periods = [available[index] for index in selected_indices]
                            group_lists = [grouped_source["groups"][period] for period in periods]
                        groups = {f"{i:04d}": usages for i, usages in enumerate(group_lists)}
                        pipe = CDPipeline({term: groups}, load_encoder(), measure, algorithm, usage_cache_dir=None)
                        sampled, embeddings, labels, scores = pipe.run_pipeline(n_sampled_usages=int(limit), random_seed=42, timeseries_type=mode)
                        values = scores[term].series
                    if metric != "JSD":
                        vectors = embeddings[term]
                        keys = sorted(vectors)
                        assigned = algorithm.fit_predict(np.concatenate([vectors[key] for key in keys]))
                        parts = np.split(assigned, np.cumsum([len(vectors[key]) for key in keys])[:-1])
                        labels[term] = dict(zip(keys, parts))
                counts = [len(embeddings[term][key]) for key in sorted(groups)]
                st.session_state["time_series_result"] = (metric, series_score_frame(periods, counts, values, mode))
                st.session_state["series_visualization"] = {
                    "word": term, "sampled": sampled[term], "embeddings": embeddings[term],
                    "labels": labels[term], "period_names": dict(zip(sorted(groups), periods)),
                    "source": source_label, "model": model_name, "mode": mode,
                }
                st.session_state.pop("metric_series_result", None)
            except Exception as error:
                st.error(f"Could not calculate the time series: {error}")
    if "time_series_result" in st.session_state:
        metric, frame = st.session_state["time_series_result"]
        analysis = st.session_state["series_visualization"]
        calculated_periods = [analysis["period_names"][key] for key in sorted(analysis["period_names"])]
        selected_periods = [available[index] for index in selected_indices]
        if selected_periods != calculated_periods:
            st.info("The results below are from the previous calculation. Select Calculate time series to apply your current period selection.")
        st.caption("Calculated periods: " + " → ".join(map(str, calculated_periods)))
        st.subheader(f"{metric} scores")
        mode = st.session_state["series_visualization"].get("mode", "consecutive")
        st.altair_chart(time_series_chart(frame, metric, mode))
        st.caption("Hover over a point for the two periods, score and number of analyzed usages in each. Points are connected across gaps even when no data exists between them. The point uses the later date, except when comparing to the last period.")
        st.download_button("Download time-series chart (SVG)", time_series_chart_svg(frame, metric, mode),
                           "time-series.svg", "image/svg+xml", key="time_series_svg")
        show_records(frame, "time_series")
        visualization = st.session_state["series_visualization"]
        st.subheader("Save analysis")
        st.caption("The bundle contains the analyzed contexts and embeddings. Treat it as private if your texts are private.")
        st.download_button("Download analysis bundle (.zip)", create_series_bundle(visualization),
                           "time-series-analysis.zip", "application/zip")
        context_rows = [{"period": visualization["period_names"][key], "cluster": int(label),
                         "text": usage.text(), "offsets": list(usage.offsets),
                         "time": str(usage.time) if usage.time is not None else None}
                        for key, usages in visualization["sampled"].items()
                        for usage, label in zip(usages, visualization["labels"][key])]
        show_records(pd.DataFrame(context_rows), "time_series_contexts")


def definitions():
    st.title("Definitions")
    st.write("Generate a definition for a target word in a specific context using the library's T5 model.")
    with st.expander("View library code"):
        st.code('import pandas as pd\nfrom languagechange.models.representation.definition import T5DefinitionGenerator\n\nusages = pd.DataFrame([{"Targets": "bank", "Context": "The river bank was green."}])\nmodel = T5DefinitionGenerator("ltg/flan-t5-definition-en-base", bsize=1)\nprint(model.generate_definitions(usages, return_df=True))', language="python")
    st.caption("The first run downloads the model; generation can be slow and requires substantial memory. Review generated definitions against the context.")
    with st.form("definition_inputs"):
        word = st.text_input("Target word", key="definition_word")
        context = st.text_area("Context sentence", key="definition_context")
        model = st.text_input("Model", value="ltg/flan-t5-definition-en-base")
        submit = st.form_submit_button("Generate definition", type="primary")
    if submit:
        st.session_state.pop("definition_result", None)
        if not word.strip() or not context.strip() or not model.strip():
            st.error("Enter a target word, context, and model.")
        else:
            try:
                from languagechange.models.representation.definition import T5DefinitionGenerator
                with st.spinner("Loading model and generating a definition..."):
                    generator = T5DefinitionGenerator(model.strip(), bsize=1, sampling=False)
                    frame = generator.generate_definitions(pd.DataFrame([{"Targets": word.strip(), "Context": context.strip()}]), return_df=True)
                st.session_state["definition_result"] = frame
            except Exception as error:
                st.error(f"Could not generate a definition: {error}")
    if "definition_result" in st.session_state:
        show_records(st.session_state["definition_result"], "definitions")


def prompt_error_details(error, stage):
    """Report the underlying error category without exposing provider content."""
    seen = set()
    root = error
    while id(root) not in seen:
        seen.add(id(root))
        nested = root.__cause__ or root.__context__
        if nested is None or id(nested) in seen:
            break
        root = nested
    name = type(root).__name__
    status = getattr(root, "status_code", None)
    code = f", HTTP {status}" if isinstance(status, int) and 100 <= status <= 599 else ""
    return f"Could not complete {stage} ({name}{code}). Check the provider configuration and try again."


def prompting():
    st.title("Prompting")
    st.write("Compare two uses with a Groq chat model using LanguageChange's DURel schema.")
    st.subheader("How to read the score")
    st.write("The score describes how related the target word’s meanings are in the two contexts:")
    st.markdown("**1 — Unrelated**  ·  **2 — Distantly related**  ·  **3 — Closely related**  ·  **4 — Same meaning**")
    st.caption("The score compares the meaning of the word, not whether the sentences are identical. Review the model’s judgment alongside the contexts.")
    with st.expander("View library code"):
        st.code('from languagechange.models.representation.prompting import PromptModel\n\n# Set provider keys in the environment; usages contains two TargetUsage objects.\nmodel = PromptModel("openai/gpt-oss-120b", model_provider="groq")\nmodel.set_structure("DURel")\nresponse = model.get_response(usages)\nprint(response)', language="python")
    st.caption("This sends both contexts to the configured provider. Configure GROQ_API_KEY and LANGSMITH_API_KEY in the server environment and install langchain-groq before running.")
    with st.form("prompt_inputs"):
        model = st.text_input("Groq model", value="openai/gpt-oss-120b")
        word = st.text_input("Exact target word", key="prompt_word")
        first = st.text_area("First context")
        second = st.text_area("Second context")
        submit = st.form_submit_button("Send comparison request", type="primary")
    if submit:
        st.session_state.pop("prompt_result", None)
        if not model.strip() or not word.strip() or not first or not second:
            st.error("Enter a model, target word, and two contexts.")
        elif not all(os.environ.get(key) for key in ("GROQ_API_KEY", "LANGSMITH_API_KEY")):
            st.error("Set GROQ_API_KEY and LANGSMITH_API_KEY in the server environment first.")
        else:
            stage = "input validation"
            try:
                from languagechange.models.representation.prompting import PromptModel
                from languagechange.usages import TargetUsage
                target = word.strip()
                positions = [text.lower().find(target.lower()) for text in (first, second)]
                if any(position < 0 for position in positions):
                    raise ValueError("The exact target word must appear in both contexts.")
                usages = [TargetUsage(text, (pos, pos + len(target))) for text, pos in zip((first, second), positions)]
                with st.spinner("Waiting for the provider..."):
                    stage = "Groq model setup"
                    llm = PromptModel(model.strip(), model_provider="groq")
                    llm.set_structure("DURel")
                    stage = "the Groq request"
                    response = llm.get_response(usages)
                record = response.model_dump() if hasattr(response, "model_dump") else {"response": str(response)}
                st.session_state["prompt_result"] = pd.DataFrame([record])
            except Exception as error:
                if stage == "input validation" and isinstance(error, ValueError):
                    st.error("The exact target word must appear in both contexts.")
                else:
                    st.error(prompt_error_details(error, stage))
    if "prompt_result" in st.session_state:
        show_records(st.session_state["prompt_result"], "prompt_response")


def evaluation():
    from languagechange.benchmark import SemanticChangeEvaluationDataset
    from languagechange.usages import Target

    st.title("Benchmark evaluation")
    st.write("Evaluate predictions against gold scores in a CSV file. Columns: word, gold, prediction.")
    with st.expander("View library code"):
        st.code('from languagechange.benchmark import SemanticChangeEvaluationDataset\nfrom languagechange.usages import Target\n\ndataset = SemanticChangeEvaluationDataset()\ndataset.graded_task = {Target("word1"): 0.2, Target("word2"): 0.8, Target("word3"): 0.5}\npredictions = {"word1": 0.1, "word2": 0.9, "word3": 0.4}\nprint(dataset.evaluate_gcd(predictions))', language="python")
    st.caption("For binary change the library reports accuracy; for graded change it reports Spearman correlation.")
    with st.form("evaluation_inputs"):
        file = st.file_uploader("Scores CSV", type="csv")
        task = st.selectbox("Task", ["Graded", "Binary"])
        submit = st.form_submit_button("Evaluate", type="primary")
    if submit:
        st.session_state.pop("evaluation_result", None)
        try:
            if file is None:
                raise ValueError("Upload a CSV file.")
            frame = pd.read_csv(file)
            if not {"word", "gold", "prediction"}.issubset(frame.columns):
                raise ValueError("CSV must contain word, gold, and prediction columns.")
            if frame.empty or frame['word'].isna().any() or frame['word'].duplicated().any():
                raise ValueError("Provide nonempty, unique words.")
            frame['gold'] = pd.to_numeric(frame['gold'], errors='raise')
            frame['prediction'] = pd.to_numeric(frame['prediction'], errors='raise')
            if not np.isfinite(frame[['gold','prediction']].to_numpy()).all():
                raise ValueError("Scores must be finite numbers.")
            if task == 'Binary' and not frame[['gold','prediction']].isin([0,1]).all().all():
                raise ValueError("Binary scores must be 0 or 1.")
            if task == 'Graded' and len(frame) < 3:
                raise ValueError("Graded evaluation requires at least three words to report a p-value.")
            dataset = SemanticChangeEvaluationDataset()
            scores = {Target(str(row.word)): float(row.gold) for row in frame.itertuples()}
            predictions = {str(row.word): float(row.prediction) for row in frame.itertuples()}
            if task == 'Binary':
                dataset.binary_task = scores
                value = dataset.evaluate_cd(predictions)
                output = {"metric": "accuracy", "score": float(value)}
            else:
                dataset.graded_task = scores
                value = dataset.evaluate_gcd(predictions)
                output = {"metric": "spearman_rho", "score": float(value.statistic), "p_value": float(value.pvalue)}
            if not np.isfinite(output['score']):
                raise ValueError("Correlation is undefined for constant scores.")
            st.session_state['evaluation_result'] = (output, frame)
        except Exception as error:
            st.error(f"Could not evaluate scores: {error}")
    if 'evaluation_result' in st.session_state:
        output, frame = st.session_state['evaluation_result']
        st.metric(output['metric'], f"{output['score']:.3f}")
        if 'p_value' in output:
            st.write(f"p-value: {output['p_value']:.4g}")
        show_records(frame, 'evaluation_predictions')
        st.download_button('Download evaluation summary (JSON)', json.dumps(output, allow_nan=False).encode(), 'evaluation.json', 'application/json')
