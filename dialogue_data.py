"""Dialogue batching, split validation and prediction I/O for emotion recognition."""
import csv
import json
from pathlib import Path

import numpy as np


LABELS = {
    "IEMOCAP": ("Happy", "Sad", "Neutral", "Angry", "Excited", "Frustrated"),
    "MELD": ("Neutral", "Surprise", "Fear", "Sadness", "Joy", "Disgust", "Anger"),
    "EmoryNLP": ("Neutral", "Joyful", "Peaceful", "Powerful", "Scared", "Mad", "Sad"),
}
SEEDS = (1475, 42, 2024, 3407, 67137)


def collate(dialogues, dataset):
    """Pad local feature arrays by dialogue. Inputs are already in utterance order."""
    if not dialogues:
        raise ValueError("Empty batch")
    fields = set(dialogues[0]) - {"labels", "dialogue_id"}
    if "text" not in fields or not fields <= {"text", "audio", "visual"}:
        raise ValueError("Expected text and optional audio and visual arrays")
    ids = [str(d["dialogue_id"]) for d in dialogues]
    if len(set(ids)) != len(ids) or any(not s.strip() for s in ids):
        raise ValueError("Dialogue IDs must be unique and nonempty")
    targets = [class_ids(d["labels"], dataset) for d in dialogues]
    lengths = np.array([len(y) for y in targets])
    valid = np.arange(lengths.max())[None, :] < lengths[:, None]
    labels = np.full(valid.shape, -1, dtype=np.int64)
    labels[valid] = np.concatenate(targets)
    batch = {"dialogue_ids": ids, "labels": labels, "mask": valid}
    for name in sorted(fields):
        arrays = []
        for d, n in zip(dialogues, lengths):
            if set(d) != fields | {"labels", "dialogue_id"}:
                raise ValueError("All dialogues must have the same fields")
            x = np.asarray(d[name], dtype=np.float32)
            if x.ndim < 2 or len(x) != n or not x.size or not np.isfinite(x).all():
                raise ValueError("Invalid or misaligned " + name + " features")
            arrays.append(x)
        # Feature axes are time, batch, then the original feature dimensions.
        values = np.concatenate(arrays, axis=0)
        padded = np.zeros(valid.shape + values.shape[1:], dtype=np.float32)
        padded[valid] = values
        batch[name] = padded.swapaxes(0, 1)
    return batch


def class_ids(values, dataset):
    a = np.asarray(values)
    if a.ndim != 1 or not a.size or a.dtype.kind not in "iu":
        raise ValueError("Class IDs must be a nonempty one-dimensional integer array")
    if a.min() < 0 or a.max() >= len(LABELS[dataset]):
        raise ValueError("Class ID outside the label set for " + dataset)
    return a.astype(np.int64, copy=False)


def identifiers(values):
    a = np.asarray(values)
    if a.ndim != 1 or not a.size or a.dtype.kind not in "iuU":
        raise ValueError("Expected a nonempty vector of string or integer IDs")
    ids = tuple(str(value).strip() for value in a)
    if not all(ids):
        raise ValueError("Empty identifier")
    return ids


def check_split(filename, test_ids):
    """Validate a user-supplied dialogue split against the evaluated dialogues."""
    data = json.loads(Path(filename).read_text(encoding="utf-8"))
    seen = set()
    counts = {}
    for part in ("train", "valid", "test"):
        entries = data.get(part)
        if not isinstance(entries, list) or any(type(x) not in (str, int) for x in entries):
            raise ValueError("Expected an ID list for " + part)
        ids = identifiers(entries)
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Duplicate or overlapping dialogue IDs in " + part)
        seen.update(ids)
        counts[part] = len(ids)
    if set(identifiers(data["test"])) != set(identifiers(test_ids)):
        raise ValueError("Predicted dialogues differ from the supplied test split")
    return counts


def load_predictions(filename, dataset):
    """Read numeric class IDs in fixed dialogue and within-dialogue order."""
    path = Path(filename)
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            needed = {"dialogue_id", "utterance_id", "label", "prediction"}
            if not needed <= set(reader.fieldnames or []):
                raise ValueError("Missing prediction CSV fields")
            rows = list(reader)
        if any(r[k] is None for r in rows for k in needed):
            raise ValueError("Incomplete CSV row")
        ids = identifiers([r["dialogue_id"] for r in rows])
        turns = identifiers([r["utterance_id"] for r in rows])
        y = class_ids([int(r["label"]) for r in rows], dataset)
        pred = class_ids([int(r["prediction"]) for r in rows], dataset)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            ids = identifiers(data["dialogue_ids"])
            turns = identifiers(data["utterance_ids"]) if "utterance_ids" in data else None
            y = class_ids(data["labels"], dataset)
            pred = class_ids(data["predictions"], dataset)
            if "probabilities" in data:
                p = data["probabilities"]
                if (p.shape != (len(y), len(LABELS[dataset])) or p.dtype.kind not in "fiu"
                        or not np.isfinite(p).all() or np.any(p < 0)
                        or not np.allclose(p.sum(1), 1, atol=1e-6)
                        or not np.array_equal(pred, p.argmax(1))):
                    raise ValueError("Probabilities disagree with the prediction schema or argmax")
    else:
        raise ValueError("Expected a .csv or .npz prediction file")
    if len(ids) != len(y) or len(y) != len(pred):
        raise ValueError("Prediction fields differ in length")
    if turns is not None and (len(turns) != len(y) or len(set(zip(ids, turns))) != len(y)):
        raise ValueError("Missing or duplicate dialogue/utterance key")
    return (ids, turns, tuple(y)), y, pred
