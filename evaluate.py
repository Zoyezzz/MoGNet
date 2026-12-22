"""Score saved utterance predictions or compare paired five-seed runs."""
import argparse
import json
from pathlib import Path

from dialogue_data import LABELS, SEEDS, check_split, load_predictions
from metrics import describe, paired_test, scores


def evaluate(dataset, predictions, reference=None, split=None):
    """Evaluate a single file or a directory with one CSV/NPZ for each seed."""
    key = None

    def score_file(path):
        nonlocal key
        row_ids, truth, predictions = load_predictions(path, dataset)
        if key is None:
            key = row_ids
        elif row_ids != key:
            raise ValueError("Different utterance keys, row order or labels across runs")
        return scores(truth, predictions, dataset)

    def five_runs(folder):
        folder = Path(folder)
        if not folder.is_dir():
            raise ValueError("Paired evaluation requires two directories of five runs")
        files = [f for f in folder.iterdir() if f.suffix in (".npz", ".csv")]
        if len(files) != len(SEEDS) or {f.stem for f in files} != {str(s) for s in SEEDS}:
            raise ValueError("Provide exactly one CSV or NPZ for each of " + str(SEEDS))
        by_seed = {int(f.stem): f for f in files}
        results = {s: score_file(by_seed[s]) for s in SEEDS}
        summary = {m: describe([results[s]["scores"][m] for s in SEEDS])
                   for m in (*LABELS[dataset], "Acc", "W-F1")}
        wf1 = {s: results[s]["scores"]["W-F1"] for s in SEEDS}
        return {"by_seed": results, "summary": summary}, wf1

    report = {"dataset": dataset, "label_order": list(LABELS[dataset]), "score_unit": "percent"}
    if Path(predictions).is_dir():
        report["candidate"], candidate_wf1 = five_runs(predictions)
        if reference is not None:
            report["reference"], reference_wf1 = five_runs(reference)
            report["paired"] = paired_test(candidate_wf1, reference_wf1)
    else:
        if reference is not None:
            raise ValueError("A single file cannot supply five seed pairs")
        report["candidate"] = score_file(predictions)
    report["utterances"] = len(key[0])
    report["dialogues"] = len(set(key[0]))
    report["alignment"] = ("dialogue, utterance and label" if key[1] is not None
                           else "dialogue, row order and label")
    if split is not None:
        report["split_dialogues"] = check_split(split, key[0])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=LABELS)
    parser.add_argument("--predictions", type=Path, required=True, help="Single file or five-seed folder")
    parser.add_argument("--reference", type=Path, help="Matched five-seed reference folder")
    parser.add_argument("--split", type=Path, help="Optional dialogue split JSON")
    parser.add_argument("--output", type=Path, help="New JSON file (default stdout)")
    args = parser.parse_args()
    try:
        result = evaluate(args.dataset, args.predictions, args.reference, args.split)
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(text + "\n")
        else:
            print(text)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
