"""Evidence and sampling helpers for an existing two-corpus comparison."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from languagechange.models.change.metrics import AMD, APD, JSD, PRT
from languagechange.usages import TargetUsage


GROUPS = ("First text", "Second text")


def pair_distances(first, second):
    first, second = np.asarray(first), np.asarray(second)
    if (first.ndim != 2 or second.ndim != 2 or not len(first) or not len(second)
            or first.shape[1] != second.shape[1]):
        raise ValueError("Both corpora need compatible nonempty embedding arrays.")
    distances = cdist(first, second, metric="cosine")
    if not np.isfinite(distances).all():
        raise ValueError("Cosine distances are undefined for zero or invalid vectors.")
    return distances


def nearest_pairs(result, source_group):
    """Return the closest opposite-corpus usage for every source usage."""
    target_group = GROUPS[1] if source_group == GROUPS[0] else GROUPS[0]
    source = result["sampled"][source_group]
    target = result["sampled"][target_group]
    distances = pair_distances(result["embeddings"][source_group], result["embeddings"][target_group])
    if len(source) != distances.shape[0] or len(target) != distances.shape[1]:
        raise ValueError("Usages and embeddings are not aligned.")
    matches = distances.argmin(axis=1)
    return pd.DataFrame([{"Usage index": i, "Usage": usage.text(),
                          "Closest index": int(j), "Closest usage": target[j].text(),
                          "Cosine distance": float(distances[i, j])}
                         for i, (usage, j) in enumerate(zip(source, matches))])


def apd_evidence(result, largest=False, limit=20):
    """Return the mean and a bounded set of cross-corpus usage pairs."""
    first, second = (result["sampled"][group] for group in GROUPS)
    distances = pair_distances(*(result["embeddings"][group] for group in GROUPS))
    if distances.shape != (len(first), len(second)):
        raise ValueError("Usages and embeddings are not aligned.")
    flat = distances.ravel()
    count = min(limit, len(flat))
    indices = np.argpartition(-flat if largest else flat, count - 1)[:count]
    indices = sorted(indices, key=lambda i: (-flat[i] if largest else flat[i], i))
    rows = []
    for index in indices:
        i, j = np.unravel_index(index, distances.shape)
        rows.append({"Corpus 1 index": int(i), "Corpus 2 index": int(j),
                     "Corpus 1 usage": first[i].text(), "Corpus 2 usage": second[j].text(),
                     "Cosine distance": float(flat[index])})
    return float(flat.mean()), len(flat), pd.DataFrame(rows)


def repeated_scores(result, metric, repetitions, seed):
    """Repeat balanced sampling within the already analyzed usages."""
    first, second = (np.asarray(result["embeddings"][g]) for g in GROUPS)
    pair_distances(first, second)  # Validate the inputs, including cosine distances.
    n = min(len(first), len(second))
    if repetitions < 1:
        raise ValueError("At least one repetition is required.")
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repetitions):
        a, b = rng.choice(len(first), n, replace=False), rng.choice(len(second), n, replace=False)
        if metric == "JSD":
            labels = result["labels"]
            value = JSD().compute_scores_from_labels(np.asarray(labels[GROUPS[0]])[a],
                                                      np.asarray(labels[GROUPS[1]])[b])
        else:
            value = {"APD": APD, "PRT": PRT, "AMD": AMD}[metric]().compute_scores(first[a], second[b])
        if not np.isfinite(value):
            raise ValueError("The selected metric produced an undefined score.")
        scores.append(float(value))
    return pd.DataFrame({"Repetition": np.arange(1, repetitions + 1), "Score": scores}), n


def reference_usages(word, definitions):
    """Create target-marked inputs in the same format as usage encoding."""
    if not word.strip() or not definitions or any(not d.strip() for d in definitions):
        raise ValueError("Enter a target word and at least one nonempty definition.")
    return [TargetUsage(f"{word}: {definition}", (0, len(word))) for definition in definitions]


def definition_distances(result, definitions, definition_embeddings):
    """Return usage-to-reference cosine distances with original contexts."""
    if len(definitions) != len(definition_embeddings):
        raise ValueError("Definitions and their embeddings are not aligned.")
    rows = []
    for group in GROUPS:
        usages = result["sampled"][group]
        distances = pair_distances(result["embeddings"][group], definition_embeddings)
        if len(usages) != len(distances):
            raise ValueError("Usages and embeddings are not aligned.")
        for index, (usage, values) in enumerate(zip(usages, distances)):
            row = {"Corpus": group, "Usage index": index, "Context": usage.text()}
            row.update({f"D{i + 1}": float(value) for i, value in enumerate(values)})
            rows.append(row)
    return pd.DataFrame(rows)
