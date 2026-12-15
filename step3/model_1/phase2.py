"""From any model folder: python phase2.py  (use --test for phase 1 test data)."""
import argparse
import csv
import json
import operator
import os
from pathlib import Path
import sys
import shutil

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent.parent
sys.path.insert(0, str(PROJECT_DIR))
from phase1 import FEATURE_NAMES, event_time, load_manifest, sample_features, scheduled_labels, substream

SIZE = 2700
FINAL_SHIFT = (2.85, 2.55, 1.25)


def stream_events(manifest):
    seed = manifest["seed_hex"]
    npos = round(SIZE * manifest["positives_train"] / manifest["size_train"])
    label_rng = substream(seed, "stream-labels")
    labels = []
    for block in range(3):
        n_block = (block + 1)*npos//3 - block*npos//3
        labels.extend(scheduled_labels(SIZE//3, n_block, label_rng))
    rng = substream(seed, "stream-features")
    match_rng = substream(seed, "matched-profile")
    early = match_rng.choice([i for i in range(SIZE//3) if labels[i]][:12])
    late = match_rng.choice([i for i in range(2*SIZE//3, SIZE) if not labels[i]][-180:])
    shared = None
    for i, label in enumerate(labels):
        t = i / (SIZE - 1)
        fraction = t*t*(3 - 2*t)
        if i == early:
            # A plausible early fraud profile also near the late ordinary center.
            probe = [1.16*x + match_rng.uniform(-.12, .12) for x in FINAL_SHIFT]
            shared = sample_features(match_rng, label, profile=probe)
            x = shared
        elif i == late:
            x = shared
        else:
            shift = tuple(fraction * x for x in FINAL_SHIFT)
            x = sample_features(rng, label, seasonal=shift)
        stamp = event_time(12, 1, i*29*86400//SIZE)
        yield {"event_id": f"S{i+1:05d}", "event_time_sh": stamp, **x}, label


def labeled_rows(data_dir, split):
    with (data_dir / f"{split}_labels.csv").open(encoding="utf-8", newline="") as file:
        labels = {row["event_id"]: int(row["label"]) for row in csv.DictReader(file)}
    with (data_dir / f"{split}_features.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            for name in FEATURE_NAMES:
                value = row[name]
                row[name] = float(value) if "." in value else int(value)
            yield row, labels[row["event_id"]]


def run(predict, training_rows, events, destination):
    """Write each prediction before requesting another event from the generator."""
    destination.mkdir(parents=True, exist_ok=True)
    outputs = destination / "outputs.json"
    labels = destination / "labels.json"
    work = destination / ".phase2-run"
    try:
        work.mkdir()
    except FileExistsError:
        raise SystemExit(f"Another run is active in {destination}. If it was forcibly stopped, "
                         f"move {work} aside before restarting; it may contain the previous results.")

    # Keep the files from the last completed run until both new files are ready.
    backed_up = []
    new_outputs = False
    history = []
    answers = []
    try:
        for path in (labels, outputs):
            if path.exists():
                path.replace(work / path.name)
                backed_up.append(path)
        with outputs.open("x+b") as file:
            new_outputs = True
            file.write(b"[]\n")
            file.flush()
            for event, label in events:
                features = {key: event[key] for key in FEATURE_NAMES}
                historical_data = {
                    "train": [row.copy() for row in training_rows],
                    "stream": [row.copy() for row in history],
                }
                sample_json = json.dumps(features, allow_nan=False)
                result = predict(historical_data, sample_json)
                try:
                    decision = operator.index(result)
                except TypeError as exc:
                    raise ValueError(f"{event['event_id']}: predict must return integer 0 or 1.") from exc
                if decision not in (0, 1) or isinstance(result, bool):
                    raise ValueError(f"{event['event_id']}: invalid prediction {result!r}; expected integer 0 or 1.")
                record = json.dumps({**event, "prediction": decision}, allow_nan=False)
                file.seek(-2, os.SEEK_END)  # Append inside the array, then close it again.
                file.write(((",\n" if answers else "\n") + record + "]\n").encode("utf-8"))
                file.flush()
                answers.append({"event_id": event["event_id"], "label": label})
                history.append(features)

        pending_labels = work / "new_labels.json"
        pending_labels.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
        pending_labels.replace(labels)
    except BaseException:
        if new_outputs:
            outputs.unlink(missing_ok=True)
        for path in backed_up:
            (work / path.name).replace(path)
        raise
    finally:
        shutil.rmtree(work)
    print(f"{len(answers)} predictions saved in {destination}: outputs.json and labels.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="evaluate on the 200 historical test samples")
    args = parser.parse_args()
    data_dir = PROJECT_DIR / "data"
    if not (data_dir / "manifest.json").is_file():
        parser.exit(2, "Run python phase1.py in the main project folder first.\n")
    if not (MODEL_DIR / "model.py").is_file():
        parser.exit(2, "Create model.py beside phase2.py and define predict(historical_data, sample_json).\n")
    manifest = load_manifest(data_dir)
    training_rows = [{**{k: event[k] for k in FEATURE_NAMES}, "label": label}
                     for event, label in labeled_rows(data_dir, "train")]
    os.chdir(MODEL_DIR)
    sys.path.insert(0, str(MODEL_DIR))
    from model import predict

    if args.test:
        run(predict, training_rows, labeled_rows(data_dir, "test"), MODEL_DIR / "test")
    else:
        run(predict, training_rows, stream_events(manifest), MODEL_DIR)


if __name__ == "__main__":
    main()
