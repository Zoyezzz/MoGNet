"""Utterance metrics and paired comparisons of five training seeds."""
import itertools

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from dialogue_data import LABELS, SEEDS, class_ids


def scores(labels, predictions, dataset):
    y = class_ids(labels, dataset)
    pred = class_ids(predictions, dataset)
    if y.shape != pred.shape:
        raise ValueError("One prediction per utterance is required")
    names = LABELS[dataset]
    order = np.arange(len(names))
    p, r, f, support = precision_recall_fscore_support(y, pred, labels=order, zero_division=0)
    values = dict(zip(names, (100 * f).tolist()))
    values["Acc"] = 100 * float(accuracy_score(y, pred))
    values["W-F1"] = 100 * float(np.average(f, weights=support))
    return {
        "scores": values,
        "support": support.tolist(),
        "precision": (100 * p).tolist(),
        "recall": (100 * r).tolist(),
        "confusion_true_rows": confusion_matrix(y, pred, labels=order).tolist(),
    }


def describe(values):
    x = np.asarray(values, dtype=float)
    if x.shape != (len(SEEDS),) or not np.isfinite(x).all():
        raise ValueError("Expected five finite scores")
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half_width = float(stats.t.ppf(.975, len(x) - 1) * sd / np.sqrt(len(x)))
    return {"mean": mean, "sd": sd, "variance": float(x.var(ddof=1)),
            "ci95_mean": [mean - half_width, mean + half_width]}


def paired_test(candidate, reference):
    """Two-sided paired tests on unrounded W-F1, keyed by seed."""
    if set(candidate) != set(SEEDS) or set(reference) != set(SEEDS):
        raise ValueError("Both systems must contain the same five seed IDs")
    differences = np.array([candidate[s] - reference[s] for s in SEEDS], dtype=float)
    summary = describe(differences)
    signs = np.array(list(itertools.product((-1, 1), repeat=len(SEEDS))))
    null = np.abs((signs * differences).mean(axis=1))
    exact = float(np.mean(null >= abs(summary["mean"]) - 1e-12))
    if np.ptp(differences) <= 1e-12:
        test = {"t": None, "p_two_sided": None, "reason": "Zero variance of paired differences"}
    else:
        t, p = stats.ttest_1samp(differences, 0.0, alternative="two-sided")
        test = {"t": float(t), "p_two_sided": float(p)}
    return {"metric": "W-F1", "unit": "percentage points", "n_pairs": len(SEEDS),
            "candidate_minus_reference": dict(zip(SEEDS, differences.tolist())),
            "difference_summary": summary, "paired_t": dict(test, df=len(SEEDS) - 1),
            "exact_sign_flip": {"assignments": len(signs), "p_two_sided": exact}}
