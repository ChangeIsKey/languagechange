# Streamlit interface

## Running locally with Docker

From the project root, build and run the interface:

```bash
docker build -t languagechange-ui .
docker run --rm -p 7860:7860 languagechange-ui
```

Open http://localhost:7860 and stop the container with Ctrl+C. The Docker image disables server-local path inputs by default; upload files through the interface. Set `LANGUAGECHANGE_LOCAL_PATHS=true` only in trusted environments to enable server-local paths.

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

Choose a file type under **Corpus input**, upload two files of that type, and
enter a target word. The app shows file preparation and search messages, a
preview of found usages, embedding progress, then comparison results.
The five-stage overview follows the current comparison from preparing data to
exploring results. The middle stages run automatically after clicking **Compare
corpora**; use the results buttons or sidebar to inspect charts and scores.
To refine the comparison, return to **Compare corpora**, change the inputs or
sample size, and run it again.

- **Prepared Parquet token rows:** each file needs `token`, `lemma`, and `id`
  or `sentence_id`. Optional POS filtering uses exact tags in `pos` or
  `pos_tag`. Upload files or use server-local paths where enabled. Prepared
  corpora are searched using their existing tokens and lemmas.
- **Text files:** use UTF-8 `.txt` files. Choose spaCy or NLTK whitespace
  tokenization. spaCy matches tokens and lemmas and can filter universal POS
  tags when the installed model supports tagging. The default model is English;
  to process another language, install and select a suitable spaCy model.
  Whitespace tokenization matches exact whitespace-separated tokens, including
  attached punctuation, and does not provide lemmas or POS tags.
- **CSV/TSV, JSON/JSONL, or Parquet text rows:** preview the records and select
  text and optional date and source columns independently for each corpus.
  JSON accepts a flat object, an array of flat objects, or one object per JSONL
  line. These tables are loaded into memory and must fit available resources.
  Select **Rows are already extracted usages** only for target-specific data
  that contains a column of `[start, end]` character offsets for each context.
  Offsets must be zero-based, end-exclusive, and within the original text.
  Existing usages bypass tokenization and POS filtering; offsets are validated,
  but the app cannot verify that the input records are for the intended target.

For a small structured-input trial, choose **Upload CSV/TSV files** and upload
`ui/example-corpora/bank-earlier.csv` and `ui/example-corpora/bank-later.csv`,
or choose **Upload JSON/JSONL files** and use the corresponding `.json` files.
Search for `bank`. These examples are invented for testing, not research corpora.

Server-local paths avoid a browser upload and are available only when enabled.
Choose a limit of up to 500 usages per corpus (100 by default).
During a comparison, the app shows a searching message, a model-loading
message, and progress for completed embedding batches across both samples.
It then reports that clustering and score calculation are in progress. The
first model download can take time before the embedding progress bar starts.
The app displays a
Jensen–Shannon distance and clusters, and plots the embeddings when there are
enough examples. The first analysis may download XL-LEXEME and take several
minutes. Interpret the clusters by inspecting their contexts; comparisons with
few usages are less informative. Results include a count by cluster and a CSV
download of analyzed contexts. The same input and sampling limit use a fixed
random seed for repeatable sampling.

Use the sidebar to switch between **Compare corpora**, **Comparison scores**,
**Comparison evidence**, **Charts and clusters**, **Results and downloads**, and **Python code**.
The sidebar groups related pages. A highlighted "Start here" or "Next" label
suggests a step while every page remains available. After a comparison, the
suggestion moves to charts and then to results after the charts page is opened;
starting another comparison resets that suggestion.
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
Parquet corpus (with `token`, `lemma`, and `id` or `sentence_id` columns),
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
Search ignores letter case and matches either a plain lemma or a complete lemma
in a pipe-delimited field such as `|man|människa|`. The app also matches the
exact surface token, ignoring case, and counts each matching occurrence once.
The JSONL download includes each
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
