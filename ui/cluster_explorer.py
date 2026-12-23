"""Explore existing usage clusters and optionally define selected contexts."""

from collections import Counter
import hashlib
import json
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from ui.workflows import figure_as_svg, highlighted_text

PALETTE = ["#6D3AB5", "#C94C3A", "#C2329F", "#32AFA6", "#63A72F",
           "#2458B4", "#C1802E", "#8A4C7A", "#267E59", "#6B65B4"]


def _year(usage, period):
    """Use a recorded date, or an explicit four-digit period label."""
    time = getattr(usage, "time", None)
    value = str(time).strip() if time is not None else ""
    match = re.match(r"^(\d{4})(?:[-/].*)?$", value)
    if match:
        return int(match.group(1))
    if re.fullmatch(r"\d{4}", str(period)):
        return int(period)
    return None


def build_records(result, source_type):
    """Build one record per analyzed usage while preserving its offsets."""
    if source_type == "Text comparison":
        sources = {"First text": f"Corpus 1 · {result['filenames'][0]}",
                   "Second text": f"Corpus 2 · {result['filenames'][1]}"}
        periods = {}
    else:
        periods = result.get("period_names", {})
        source_name = result.get("source", "")
        sources = {key: (periods.get(key, key) if source_name in {"", "Uploaded corpora", "Uploaded texts"}
                         else source_name) for key in result["sampled"]}

    records = []
    for group, usages in result["sampled"].items():
        labels = result["labels"].get(group)
        if labels is None or len(labels) != len(usages):
            raise ValueError("Cluster labels and usages are not aligned.")
        period = str(periods.get(group, ""))
        for index, (usage, label) in enumerate(zip(usages, labels)):
            source_id = getattr(usage, "source_id", None)
            if source_id is None:
                source_id = getattr(usage, "identifier", None)
            records.append({"record_id": f"{group}:{index}", "cluster": int(label),
                            "text": usage.text(), "offsets": [int(offset) for offset in usage.offsets],
                            "date": str(usage.time) if getattr(usage, "time", None) is not None else None,
                            "year": _year(usage, period), "period": period or None,
                            "source": sources.get(group, "Not available"),
                            "source_id": str(source_id) if source_id is not None else None})
    return records


def analysis_signature(result, records):
    """Separate generated definitions for distinct analyses and clusterings."""
    data = {"word": result["word"], "records": records}
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def definition_summary(records, definitions):
    values = [definitions[row["record_id"]]["text"] for row in records
              if row["record_id"] in definitions and definitions[row["record_id"]]["text"].strip()]
    return Counter(value.strip() for value in values).most_common(3)


def cluster_year_data(records):
    """Aggregate dated sampled usages; each included year sums to 100%."""
    dated = [row for row in records if row["year"] is not None]
    if not dated:
        return pd.DataFrame(columns=["year", "cluster", "count", "sample_size", "share"]), []
    counts = Counter(row["cluster"] for row in records)
    top = [cluster for cluster, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:10]]
    top_set = set(top)
    df = pd.DataFrame([{"year": row["year"],
                        "cluster": f"Cluster {row['cluster']}" if row["cluster"] in top_set else "Other clusters"}
                       for row in dated])
    aggregated = df.groupby(["year", "cluster"], as_index=False).size().rename(columns={"size": "count"})
    aggregated["sample_size"] = aggregated.groupby("year")["count"].transform("sum")
    aggregated["share"] = aggregated["count"] / aggregated["sample_size"]
    return aggregated, top


def cluster_year_svg(data, colors):
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    ax = figure.subplots()
    pivot = data.pivot(index="year", columns="cluster", values="share").fillna(0).sort_index()
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot))
    for cluster in colors:
        if cluster in pivot:
            values = pivot[cluster].to_numpy()
            ax.bar(x, values, bottom=bottom, label=cluster, color=colors[cluster])
            bottom += values
    ax.set_xticks(x, [str(year) for year in pivot.index], rotation=45, ha="right")
    ax.set_ylim(0, 1)
    from matplotlib.ticker import PercentFormatter
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Year (only years with sampled usages)")
    ax.set_ylabel("Share of sampled usages")
    ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    return figure_as_svg(figure)


def _select_cluster(key, label):
    st.session_state[key] = label


def explore(result, source_type):
    """Display filtered cluster summaries, dated distribution, and contexts."""
    records = build_records(result, source_type)
    if not records:
        st.info("No analyzed usages are available.")
        return
    signature = analysis_signature(result, records)
    state_key = signature[:16]
    cache = st.session_state.setdefault("cluster_explorer_definitions", {})
    definitions = cache.setdefault(signature, {})
    st.subheader("Cluster explorer")
    st.caption("These are automatically grouped usages from the current analysis. Counts and percentages describe the analyzed sample, not corpus frequencies; cluster IDs apply only to this run.")

    source_options = sorted({row["source"] for row in records})
    years = sorted({row["year"] for row in records if row["year"] is not None})
    source = st.selectbox("Filter by corpus", ["All corpora"] + source_options, key=f"explorer_source_{state_key}")
    year_range = None
    include_undated = True
    if years:
        if len(years) > 1:
            year_range = st.slider("Year range", min_value=int(years[0]), max_value=int(years[-1]),
                                   value=(int(years[0]), int(years[-1])), key=f"explorer_year_{state_key}")
        else:
            year_range = (years[0], years[0])
        if any(row["year"] is None for row in records):
            include_undated = st.checkbox("Include usages with no year", value=True, key=f"explorer_undated_{state_key}")
    else:
        st.caption("No usable years are available for these usages; the yearly chart is hidden.")
    query = st.text_input("Search passages, definitions or source IDs", key=f"explorer_search_{state_key}").strip().casefold()
    filtered = []
    for row in records:
        if source != "All corpora" and row["source"] != source:
            continue
        if year_range and ((row["year"] is None and not include_undated) or
                           (row["year"] is not None and not year_range[0] <= row["year"] <= year_range[1])):
            continue
        definition = definitions.get(row["record_id"], {}).get("text", "")
        if query and query not in " ".join([row["text"], definition, row["source"], row["source_id"] or ""]).casefold():
            continue
        filtered.append(row)
    if not filtered:
        st.info("No analyzed usages match these filters.")
        return

    cluster_counts = Counter(row["cluster"] for row in filtered)
    order = [cluster for cluster, _ in sorted(cluster_counts.items(), key=lambda item: (-item[1], item[0]))]
    selector_key = f"explorer_cluster_{state_key}"
    options = ["All clusters"] + [f"Cluster {cluster}" for cluster in order]
    if st.session_state.get(selector_key) not in options:
        st.session_state[selector_key] = "All clusters"
    selected = st.selectbox("Filter passages by cluster", options, key=selector_key)
    colors = {f"Cluster {cluster}": PALETTE[i % len(PALETTE)] for i, cluster in enumerate(order[:10])}
    colors["Other clusters"] = "#94A3B8"

    st.subheader("Cluster summaries")
    st.caption(f"{len(filtered)} analyzed usages across {len(order)} clusters after the corpus, year and search filters. Cluster selection filters the passages below. Definitions are model outputs, not validated sense labels; different models may produce them.")
    def cards(clusters):
        cols = st.columns(3)
        for i, cluster in enumerate(clusters):
            matching = [row for row in filtered if row["cluster"] == cluster]
            dated = sorted(row["year"] for row in matching if row["year"] is not None)
            dates = f" · {dated[0]}–{dated[-1]}" if dated else " · No year available"
            summaries = definition_summary(matching, definitions)
            with cols[i % 3]:
                with st.container(border=True):
                    st.button(f"Inspect cluster {cluster}", key=f"inspect_{state_key}_{cluster}",
                              on_click=_select_cluster, args=(selector_key, f"Cluster {cluster}"))
                    st.caption(f"{len(matching)} usages · {len(matching) / len(filtered):.1%} of filtered sample{dates}")
                    if summaries:
                        st.write(summaries[0][0])
                        st.caption(f"Most frequent exact generated definition among {sum(row['record_id'] in definitions for row in matching)} defined usages.")
                        if len(summaries) > 1:
                            with st.expander("Other generated definitions"):
                                for definition, count in summaries[1:]:
                                    st.write(f"{definition} ({count})")
                    else:
                        st.caption("No generated definitions for this cluster yet.")
    cards(order[:10])
    if len(order) > 10:
        with st.expander(f"Show {len(order) - 10} smaller clusters"):
            cards(order[10:])

    st.subheader("Clusters by year")
    year_data, top = cluster_year_data(filtered)
    if year_data.empty:
        st.info("Yearly distribution is available when the analyzed usages have dates or four-digit year labels.")
    else:
        st.caption("Each bar shows cluster shares within that year's filtered sample. Sample sizes are shown on hover. Undated usages are excluded; missing years are not added.")
        chart = alt.Chart(year_data).mark_bar().encode(
            x=alt.X("year:O", title="Year", sort="ascending"),
            y=alt.Y("share:Q", title="Share of sampled usages", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("cluster:N", title="Cluster", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                            sort=list(colors)),
            tooltip=[alt.Tooltip("year:O", title="Year"), alt.Tooltip("cluster:N", title="Cluster"),
                     alt.Tooltip("count:Q", title="Usages"), alt.Tooltip("sample_size:Q", title="Year sample size"),
                     alt.Tooltip("share:Q", title="Year share", format=".1%")],
        )
        st.altair_chart(chart)
        st.download_button("Download clusters by year (SVG)", cluster_year_svg(year_data, colors),
                           "clusters-by-year.svg", "image/svg+xml", key=f"explorer_svg_{state_key}")
        with st.expander("View yearly chart data"):
            st.dataframe(year_data.rename(columns={"year": "Year", "cluster": "Cluster", "count": "Usages",
                                                   "sample_size": "Year sample size", "share": "Share"}), hide_index=True)

    passages = filtered if selected == "All clusters" else [row for row in filtered if f"Cluster {row['cluster']}" == selected]
    st.subheader("Definitions and source passages")
    st.caption("Definitions are optional generated suggestions. Source identifiers are shown only when supplied by the corpus.")
    total_pages = max(1, (len(passages) + 19) // 20)
    page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, key=f"explorer_page_{state_key}_{selected}_{total_pages}")
    st.caption(f"{len(passages)} matching usages · page {page} of {total_pages}")
    page_rows = passages[(int(page) - 1) * 20:int(page) * 20]
    for row in page_rows:
        definition = definitions.get(row["record_id"], {})
        with st.container(border=True):
            meta, passage = st.columns([1, 3])
            with meta:
                st.write(f"**Cluster {row['cluster']}**")
                st.caption(f"Year: {row['year'] if row['year'] is not None else 'Not available'}")
                st.caption(f"Source: {row['source']}")
                st.caption(f"Source ID: {row['source_id'] if row['source_id'] is not None else 'Not available'}")
            with passage:
                st.markdown(highlighted_text(row["text"], row["offsets"]), unsafe_allow_html=True)
                if definition:
                    st.write("Generated definition:", definition["text"])
                    st.caption(f"Model: {definition['model']}")
                else:
                    st.caption("No generated definition for this usage.")

    with st.expander("Generate definitions for selected passages"):
        st.caption("Select up to 20 passages from this page. The default T5 model is English; choose a suitable model for your language. The first run may download a large model. Results are kept in this session and do not change cluster assignments.")
        choices = {row["record_id"]: row for row in page_rows}
        selected_ids = st.multiselect("Passages on this page", list(choices), max_selections=20,
                                      format_func=lambda item: f"Cluster {choices[item]['cluster']} · {choices[item]['year'] or 'no year'} · {choices[item]['text'][:100]}",
                                      key=f"explorer_definition_selection_{state_key}_{selected}_{int(page)}_{hashlib.sha256('|'.join(choices).encode()).hexdigest()[:12]}")
        model = st.text_input("Definition model", value="ltg/flan-t5-definition-en-base", key=f"explorer_model_{state_key}")
        if st.button("Generate selected definitions", key=f"explorer_generate_{state_key}"):
            if not selected_ids or not model.strip():
                st.error("Choose at least one passage and enter a model name.")
            else:
                try:
                    selected_rows = [choices[item] for item in selected_ids]
                    for row in selected_rows:
                        start, end = row["offsets"]
                        if not 0 <= start < end <= len(row["text"]):
                            raise ValueError("A selected passage has invalid target offsets.")
                    from languagechange.models.representation.definition import T5DefinitionGenerator
                    with st.spinner("Loading the definition model; this may take several minutes..."):
                        generator = T5DefinitionGenerator(model.strip(), bsize=4, sampling=False)
                    progress = st.progress(0, text="Generating definitions...")
                    completed = 0
                    for start in range(0, len(selected_rows), 4):
                        batch = selected_rows[start:start + 4]
                        inputs = pd.DataFrame([{"Targets": row["text"][row["offsets"][0]:row["offsets"][1]],
                                                "Context": row["text"]} for row in batch])
                        generated = generator.generate_definitions(inputs, return_df=True)
                        if "Generated_Definition" not in generated or len(generated) != len(batch):
                            raise ValueError("The model returned an unexpected number of definitions.")
                        for row, definition in zip(batch, generated["Generated_Definition"]):
                            if isinstance(definition, str) and definition.strip():
                                definitions[row["record_id"]] = {"text": definition.strip(), "model": model.strip()}
                        completed += len(batch)
                        progress.progress(completed / len(selected_rows), text=f"Processed {completed} of {len(selected_rows)} passages")
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not generate all definitions: {error}")
                    st.caption("Any definitions completed before the error remain available in this session.")

    export = [{"cluster": row["cluster"], "year": row["year"], "date": row["date"],
               "source": row["source"], "source_id": row["source_id"], "text": row["text"],
               "offsets": row["offsets"], "definition": definitions.get(row["record_id"], {}).get("text"),
               "definition_model": definitions.get(row["record_id"], {}).get("model")}
              for row in passages]
    jsonl = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in export)
    st.download_button("Download filtered passages (JSONL)", jsonl.encode("utf-8"),
                       "cluster-passages.jsonl", "application/x-ndjson", key=f"explorer_jsonl_{state_key}")
