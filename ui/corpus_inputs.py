"""Read user-selected corpus formats and preserve target offsets."""

import io
import json
from numbers import Integral

import numpy as np
import pandas as pd
from nltk.tokenize import WhitespaceTokenizer

from languagechange.usages import TargetUsage, TargetUsageList


def read_table(data, filename):
    """Read a flat CSV, TSV, JSON array/object or JSONL corpus."""
    name = filename.lower()
    try:
        if name.endswith('.parquet'):
            frame = pd.read_parquet(io.BytesIO(data))
        elif name.endswith(('.csv', '.tsv')):
            frame = pd.read_csv(io.BytesIO(data), sep='\t' if name.endswith('.tsv') else ',', dtype=object)
        elif name.endswith(('.json', '.jsonl', '.ndjson')):
            text = data.decode('utf-8-sig')
            if name.endswith(('.jsonl', '.ndjson')):
                records = [json.loads(line) for line in text.splitlines() if line.strip()]
            else:
                records = json.loads(text)
                if isinstance(records, dict):
                    records = [records]
            if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
                raise ValueError('JSON must contain an object, an array of objects, or one object per JSONL line.')
            frame = pd.DataFrame(records)
        else:
            raise ValueError('Choose a Parquet, CSV, TSV, JSON, JSONL or NDJSON file.')
    except (UnicodeDecodeError, json.JSONDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError, OSError) as error:
        raise ValueError(f'Could not read {filename}: {error}') from error
    if frame.empty or not len(frame.columns):
        raise ValueError(f'{filename} has no records to analyze.')
    if any(not isinstance(col, str) or not col for col in frame.columns):
        raise ValueError('Every column must have a nonempty name.')
    return frame


def _optional(value):
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return None
    value = str(value).strip()
    return value or None


def extract_usages(text, word, tokenizer='spacy', nlp=None, pos=None, time=None, source_id=None):
    """Extract exact offsets within the original text or original sentence."""
    if not isinstance(text, str):
        raise ValueError('The selected text must contain text strings.')
    target = word.strip().casefold()
    if not target:
        raise ValueError('Enter a target word.')
    matches = TargetUsageList()
    if tokenizer == 'whitespace':
        if pos:
            raise ValueError('POS filtering requires the spaCy tokenizer and a tagging model.')
        for start, end in WhitespaceTokenizer().span_tokenize(text):
            if text[start:end].casefold() == target:
                matches.append(TargetUsage(text, (start, end), time=time, source_id=source_id))
    elif tokenizer == 'spacy':
        if nlp is None:
            raise ValueError('An installed spaCy model is required.')
        if len(text) > nlp.max_length:
            raise ValueError('The text is too long for the selected spaCy model; split it into smaller rows or paragraphs.')
        if pos and not any(nlp.has_pipe(name) for name in ('tagger', 'morphologizer')):
            raise ValueError('The selected spaCy model does not provide POS tagging.')
        doc = nlp(text)
        for sent in doc.sents:
            for token in sent:
                if (token.text.casefold() == target or token.lemma_.casefold() == target) and (not pos or token.pos_ == pos):
                    matches.append(TargetUsage(sent.text, (token.idx - sent.start_char, token.idx - sent.start_char + len(token.text)),
                                               time=time, source_id=source_id, pos_tag=token.pos_ or None))
    else:
        raise ValueError('Unknown tokenizer.')
    return matches


def extract_text_file(text, word, tokenizer='spacy', nlp=None, pos=None):
    """Use each nonempty line as a paragraph to avoid whole-file contexts."""
    usages = TargetUsageList()
    for paragraph in text.splitlines():
        if paragraph.strip():
            usages.extend(extract_usages(paragraph, word, tokenizer, nlp, pos))
    return usages


def usages_from_table(frame, text_column, word, tokenizer='spacy', nlp=None, pos=None,
                      date_column=None, source_column=None, offsets_column=None):
    """Extract from rows, or validate rows already containing target offsets."""
    usages = TargetUsageList()
    for row_number, (_, row) in enumerate(frame.iterrows(), start=1):
        text = row[text_column]
        if text is None or (not isinstance(text, (list, dict, np.ndarray)) and pd.isna(text)):
            continue
        if not isinstance(text, str):
            raise ValueError(f'Row {row_number}: the selected text column must contain text strings, not nested values.')
        if not text.strip():
            continue
        date = _optional(row[date_column]) if date_column else None
        source = _optional(row[source_column]) if source_column else None
        if offsets_column:
            offsets = row[offsets_column]
            try:
                if isinstance(offsets, str):
                    offsets = json.loads(offsets)
                if not isinstance(offsets, (list, tuple, np.ndarray)) or len(offsets) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in offsets):
                    raise ValueError
                start, end = map(int, offsets)
                if not 0 <= start < end <= len(text):
                    raise ValueError
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f'Row {row_number}: offsets must be [start, end] within the text.') from error
            usages.append(TargetUsage(text, (start, end), time=date, source_id=source))
        else:
            usages.extend(extract_usages(text, word, tokenizer, nlp, pos, date, source))
    return usages
