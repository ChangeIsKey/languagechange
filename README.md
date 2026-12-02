# LanguageChange

LanguageChange is a Python toolkit for exploring lexical semantic change across corpora and time. It comes with data loaders, embedding pipelines, cluster and comparison methods, evaluation utilities as well as plotting helpers so you can go from raw corpora to change scores and visual analyses in a single workflow.

## Key Features
- Ready-to-use benchmarks (SemEval 2020, DWUG) plus helpers for your own corpora.
- Static and contextualised representation pipelines (count, PPMI, SVD, transformer-based) with caching.
- Alignment and comparison utilities (e.g. Orthogonal Procrustes) and standard change metrics such as PRT and APD.
- Plotting helpers for DWUG graphs, embeddings clusters to inspect model behaviour visually.

## Installation

```bash
pip install langchange
```

LanguageChange requires Python 3.11 or later and depends on PyTorch, transformers, and several NLP/visualisation libraries. Installing inside a virtual environment is recommended.

## Streamlit interface

To run the interface locally, check out this branch and create a virtual
environment. The following commands are for macOS and Linux, using Python 3.11
or later:

```bash
git clone https://github.com/ChangeIsKey/languagechange.git
cd languagechange
git checkout feature/streamlit-ui
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ui]'
python -m spacy download en_core_web_sm
python -m streamlit run ui/app.py
```

The example uses `python3.12`; use your installed Python 3.11-or-newer
executable if it has a different name. Check its version with
`python3.12 --version` before creating the environment.
Open the **Local URL** shown in the terminal and keep the terminal running.
On Windows, activate the environment with `.venv\Scripts\activate` in
Command Prompt or `.venv\Scripts\Activate.ps1` in PowerShell. The English
spaCy model is needed for raw-text search; prepared Parquet corpora use their
existing lemmas. Internet access is needed for the initial package and model
downloads. For a quick test, select **Upload text files** and use `ui/Text1.txt`
and `ui/Text2.txt` with the target word `bank`; these are illustrative examples.

The project disables Streamlit's file watcher to avoid triggering optional
Transformers image imports. Restart Streamlit after changing app code.

Choose two prepared token-level `.parquet` corpora and enter a lemma to compare
its usage across them. Each Parquet file must contain `id`, `token`, and `lemma`
columns; matching is exact and case-sensitive. Upload files or provide paths
to files on the computer running Streamlit. Server-local paths avoid a browser
upload and are recommended for large prepared corpora. For smaller examples,
choose **Upload text files** to analyze English UTF-8 `.txt` files with spaCy.
Choose a limit of up to 500 usages per corpus (100 by default).
The app displays a
Jensen–Shannon distance and clusters, and plots the embeddings when there are
enough examples. The first analysis may download XL-LEXEME and take several
minutes. Interpret the clusters by inspecting their contexts; comparisons with
few usages are less informative. Results include a count by cluster and a CSV
download of analyzed contexts. The same input and sampling limit use a fixed
random seed for repeatable sampling.

Use the sidebar to switch between **Compare corpora**, **Comparison scores**,
**Comparison evidence**, **Charts and clusters**, **Results and downloads**, and **Python code**.
Charts and clusters includes a cluster distribution, usage embedding plot, and
cluster explorer. The explorer summarizes the analyzed sample, filters passages
by corpus, year, cluster or search text, and highlights the target. When years
are available it shows each cluster's share of sampled usages by year, with an
SVG download. Source IDs appear only if supplied by the analysis. Users can
optionally generate definitions for selected passages; these are model outputs
for the existing clusters, not validated sense labels. The default definition
model is English and may need to download on first use. Comparison scores use the latest comparison; Results and downloads provides previews and
downloads of the generated JSONL and CSV records. Python code offers copyable Python
examples. Results are kept for the current browser session.

The interface also includes **Find word usages** for an English text or token-level
Parquet corpus (with `id`, `token`, and `lemma` columns),
**Word embeddings** for inspecting comparison embeddings, **Change over time** for
multiple uploaded periods, **Generate definitions** using a T5 model,
**Compare two meanings** using Groq, and **Evaluate predictions** for a CSV of gold and predicted scores.
Time series files must be supplied in chronological order. Model workflows may
download large files and take significant time or memory. Prompting sends the
entered contexts to Groq and requires `langchain-groq`, `GROQ_API_KEY`, and
`LANGSMITH_API_KEY` configured in the server environment. Evaluation CSVs need
`word`, `gold`, and `prediction` columns. These workspaces currently support the
specific workflows described here, not every library dataset or model.

For the optional Groq prompting feature, also install its integration package:

```bash
python -m pip install langchain-groq
```

Set `GROQ_API_KEY` and `LANGSMITH_API_KEY` in the environment before starting
Streamlit. These keys are only needed for **Compare two meanings**. Keep them
private and do not commit them to the repository.

In Find word usages, upload a Parquet file or provide a path on the app's computer.
Dated Parquet matches can be grouped by year, exact date, or
inclusive year intervals such as `1780-1781, 1782-1784`. A `date` column is
required for grouping; undated text can still be searched and sampled overall.
Choose random or per-group sampling to export a repeatable selection. Parquet
lemma matching is exact and case-sensitive. The JSONL download includes each
context, target offsets, date, source, lemma, and selected group.
The interface highlights the matched target in displayed contexts using its
recorded offsets. Downloaded JSONL, CSV and analysis bundles retain the
original text and offsets without display markup.
Browser uploads are held by Streamlit and have an upload size limit; Parquet
search reads batches but still collects matching usages in memory. Large raw
texts require additional preprocessing and can be slow or memory-intensive.
When at least two dated groups are available, select **Use these groups in
Time series**. On the time-series page, choose the available years, dates or
intervals to include before calculating; at least two are required. The selected
groups remain in chronological order. For uploaded period files, the user must
provide the files in chronological order; filenames are treated as labels, not
inferred dates. Saved bundles also allow selecting their recorded periods. The time-series limit
may sample the selected groups again. After calculation, choose **Time series**
in Charts and clusters to inspect the period clusters and embedding plot. These
results remain in the current browser session.

After a time series has been calculated, select **Comparison scores**, choose
**Time series** under **Data for metric** when both data sources are present,
and calculate JSD, APD, or PRT to see its line chart and download the scores.
When period labels are years or exact ISO dates (YYYY-MM-DD), points use the later date for consecutive and
first-period comparisons, and the earlier year for comparisons to the last
period. Hover over a point to see both periods and the number of analyzed
usages in each, after sampling. Lines connect adjacent points even across
periods without data. Other labels show the compared
pair. A two-corpus comparison produces one score, not a trend line.

After calculating a time series, download the analysis bundle to retain the
period names, analyzed contexts and aligned embeddings. In a later session,
select **Saved analysis bundle** in Change over time, upload that ZIP, and choose a
metric and comparison mode to recalculate without encoding again. The uploaded
bundle must be one created by this interface; the app validates its structure,
offsets and array alignment but cannot verify the model provenance recorded in
the file. The uncompressed bundle limit is 200 MB (64 MB per embedding array).
Bundles contain the analyzed text, so handle them as you would the source data.
Time-series contexts and cluster labels are also downloadable as JSONL/CSV,
embedding plots with enough usages, cluster charts, and time-series charts can
be downloaded as SVG.

After a two-corpus comparison, **Comparison evidence** shows average pairwise
distance (APD), which averages cosine distances between usages in the two
corpora. Distances can reflect topic or corpus composition as well as meaning
differences.

The same workspace can repeat balanced sampling over the usages already
analyzed for APD, PRT or JSD. It reports the sample size, seed and score
variation. JSD uses the existing cluster labels rather than refitting clusters.
These variations are not confidence intervals; when the analyzed groups have
equal size, each repetition contains the same usages. Reference definitions
can also be entered one per line and encoded as `word: definition` with the
same XL-LEXEME model. The resulting cosine distances and contexts are
downloadable. They depend on the model and wording and are not sense labels
or probabilities. Both features use the analyzed sample, which may itself be
limited by the comparison's usage cap.

## Quickstart

LanguageChange can be used to analyze data from from scratch. 


```python

from languagechange.corpora import HistoricalCorpus, LinebyLineCorpus
from languagechange.search import SearchTerm
from sklearn.cluster import AgglomerativeClustering
from languagechange.models.change.metrics import JSD
from languagechange.models.representation.contextualized import XL_LEXEME
from languagechange.pipeline import CDPipeline
from languagechange.visualization import Visualizer


# Read two novels downloaded from gutenberg.org.
# Pride and prejudice (pp): https://www.gutenberg.org/cache/epub/42671/pg42671.txt
# Little women (lw): https://www.gutenberg.org/cache/epub/37106/pg37106.txt

# Loads the data, tokenizes and lemmatizes.
pp_corpus = LinebyLineCorpus("pp.txt", 1813)
lw_corpus = LinebyLineCorpus("lw.txt", 1868)

# Loads into HistoricalCorpus classes to compare across time.
novels = HistoricalCorpus([pp_corpus, lw_corpus])

# Define target word of interest.
target = "agreeable"
search_term = SearchTerm(lemma=target)
term = str(search_term)

# Retrieves the target usages.
pp_usages = pp_corpus.search(search_term)
lw_usages = lw_corpus.search(search_term)
all_usages = pp_usages + lw_usages

# Initialize model, cluster method and vector comparison metrics (JSD).
model = XL_LEXEME()
clustering_algorithm = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=0.5,
    linkage="complete",
    metric="cosine",
)
metric = JSD()

# Initializes pipeline
pipeline = CDPipeline(
    all_usages,
    model,
    metric,
    clustering_algorithm,
)

# Run the pipeline
sampled, embeddings, cluster_labels, change_scores = (
    pipeline.run_pipeline()
)


# Initializes the visualizer
visualizer = Visualizer(
    usages=sampled[term],
    embeddings=embeddings[term],
    cluster_labels=cluster_labels[term],
    target=term,
)

# Visualizes the usage embedding clusters
visualizer.plot_usage_embeddings()

```


Or be used with several predefined datasets. For example, the test data from [SemEval2020 task 1](https://aclanthology.org/2020.semeval-1.1/) for unsupervised lexical semantic change detection. See the [resources file](languagechange/resources_hub.json) for all our supported datasets.

```python

# Initializes a DWUG dataset
dwug = DWUG(dataset='DWUG', language='EN', version='3.0.0')

# Initialize the XL-LEXEME model
model = XL_LEXEME()

# Define a target word (with POS) to analyze.
target = "plane_nn"

# Retrieve the target usages for that word.
target_usages = dwug.get_word_usages(target) 

# Annotate and cluster the target word using XL-LEXEME
dwug.annotate_and_cluster(target, model)

```

## Development Setup

Clone the repository and install an editable build with the project extras you need:

```bash
git clone https://github.com/ChangeIsKey/languagechange.git
cd languagechange
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Running the examples may require additional packages listed under each example directory.

## Documentation

For walkthrough tutorials and the API reference guide, please visit our official [documentation](https://languagechange.readthedocs.io/en/latest/). There are also documented notebooks and scripts in our [examples](examples/) folder.

## Citation

The library is under active development. If it supports your research, please cite it as:

```
@misc{languagechange,
  title = {LanguageChange: A Python library for studying semantic change},
  author = {{Change is Key!}},
  year = {n.d.}
}
```

## Credits

LanguageChange is developed by the [*Change is Key!*](https://www.changeiskey.org/) team with support from Riksbankens Jubileumsfond (grant M21-0021). Contributions and feedback are very welcome—feel free to open issues or pull requests.
