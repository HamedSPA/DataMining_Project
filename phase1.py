"""Generate the Phase 1 data for the Nowruz payment-monitoring project.

Run: python phase1.py
Requires Python 3.9+ and only the standard library.
"""
import argparse
import csv
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import random
import secrets
from tempfile import TemporaryDirectory

VERSION = "nowruz-cardholder-v2"
FILES = ("train_features.csv", "train_labels.csv", "test_features.csv", "test_labels.csv")
FEATURE_NAMES = (
    "purchase_count_24h", "distinct_merchants_24h", "total_spend_irr",
    "mean_purchase_irr", "smallest_purchase_irr", "largest_purchase_irr",
    "purchase_span_minutes", "mean_gap_minutes", "shortest_gap_minutes",
    "longest_gap_minutes",
)


def substream(seed, name):
    """Give independent, repeatable random draws to each component."""
    digest = hashlib.sha256(f"{VERSION}/{seed}/{name}".encode("ascii")).digest()
    return random.Random(int.from_bytes(digest, "big"))


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(fields):
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(canonical).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def scheduled_labels(size, positives, rng):
    labels = [1] * positives + [0] * (size - positives)
    rng.shuffle(labels)
    return labels


def latent_profile(rng, label):
    direction = [rng.gauss(0, 1) for _ in range(3)]
    if not label:
        return direction
    # An isotropic Gaussian direction normalized to unit length is uniform
    # on the sphere. The fraud radius exceeds that of most ordinary profiles.
    length = math.hypot(*direction)
    while length == 0:
        direction = [rng.gauss(0, 1) for _ in range(3)]
        length = math.hypot(*direction)
    radius = rng.uniform(4.4, 5.7)
    return [radius * v / length for v in direction]


def relative_weights(rng, n, spread):
    # Positive weights with mean one; create actual purchases and intervals.
    values = [rng.uniform(-1, 1) for _ in range(n)]
    mean = sum(values) / n
    return [1.0 + spread * (v - mean) for v in values]


def sample_features(rng, label, seasonal=(0.0, 0.0, 0.0), profile=None):
    latent = latent_profile(rng, label) if profile is None else profile
    activity, price, timing = [x + s for x, s in zip(latent, seasonal)]
    count = max(3, round(7.3 + 0.85 * activity + 0.17 * rng.gauss(0, 1)))
    merchants = round(4.6 + .61 * activity + .12 * timing + .42 * rng.gauss(0, 1))
    merchants = min(count, max(1, merchants))
    mean_amount = max(200000, 2550000 + 230000 * price + 42000 * rng.gauss(0, 1))
    amounts = [max(1, round(mean_amount * w)) for w in relative_weights(rng, count, .28)]
    span = min(1439, max(20, round(455 + 41 * timing + 7 * activity + 8 * rng.gauss(0, 1), 2)))
    gap_mean = span / (count - 1)
    gaps = [gap_mean * w for w in relative_weights(rng, count - 1, .31)]
    return {
        "purchase_count_24h": count, "distinct_merchants_24h": merchants,
        "total_spend_irr": sum(amounts), "mean_purchase_irr": round(sum(amounts) / count, 2),
        "smallest_purchase_irr": min(amounts), "largest_purchase_irr": max(amounts),
        "purchase_span_minutes": span, "mean_gap_minutes": round(gap_mean, 2),
        "shortest_gap_minutes": round(min(gaps), 2), "longest_gap_minutes": round(max(gaps), 2),
    }


def event_time(month, day, offset_seconds):
    """Local Solar Hijri timestamps, within months 10--12 of year 1404."""
    elapsed = timedelta(seconds=offset_seconds)
    day += elapsed.days
    while month < 12 and day > 30:
        month += 1
        day -= 30
    hours, remainder = divmod(elapsed.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"1404-{month:02d}-{day:02d} {hours:02d}:{minutes:02d}:{seconds:02d}"


def write_split(dest, name, size, positives, seed, start_day, days, prefix):
    labels = scheduled_labels(size, positives, substream(seed, name + "-labels"))
    rng = substream(seed, name + "-features")
    with (dest / f"{name}_features.csv").open("w", encoding="utf-8", newline="") as x, \
         (dest / f"{name}_labels.csv").open("w", encoding="utf-8", newline="") as y:
        xout = csv.DictWriter(x, ["event_id", "event_time_sh", *FEATURE_NAMES], lineterminator="\n")
        yout = csv.writer(y, lineterminator="\n")
        xout.writeheader()
        yout.writerow(["event_id", "label"])
        for i, label in enumerate(labels):
            eid = f"{prefix}{i+1:05d}"
            stamp = event_time(10, 1, start_day*86400 + i*days*86400//size)
            xout.writerow({"event_id": eid, "event_time_sh": stamp, **sample_features(rng, label)})
            yout.writerow([eid, label])


def generate(dest, seed=None):
    if seed is None:
        seed = secrets.token_hex(16)
    positives = substream(seed, "prevalence").randint(160, 200)
    write_split(dest, "train", 2000, positives, seed, 0, 50, "H")
    write_split(dest, "test", 200, round(200 * positives / 2000), seed, 50, 10, "T")
    fields = {"version": VERSION, "seed_hex": seed, "size_train": 2000,
              "positives_train": positives, "files": {name: sha_file(dest / name) for name in FILES}}
    manifest = {**fields, "dataset_id": fingerprint(fields)}
    write_json(dest / "manifest.json", manifest)
    return manifest


def load_manifest(directory, check_files=True):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    fields = dict(manifest)
    dataset_id = fields.pop("dataset_id")
    if manifest["version"] != VERSION or fingerprint(fields) != dataset_id:
        raise ValueError("Manifest version or dataset fingerprint mismatch.")
    if check_files:
        for name in FILES:
            if sha_file(directory / name) != manifest["files"][name]:
                raise ValueError(f"Phase 1 file differs from its manifest: {name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data", help="new output directory (default: data)")
    args = parser.parse_args()
    dest = args.out
    if dest.exists():
        try:
            manifest = load_manifest(dest)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            parser.exit(2, f"Cannot reuse {dest}: {exc}. Choose a new --out.\n")
        print(f"Reusing the existing dataset in {dest}.")
        print("Dataset ID:", manifest["dataset_id"])
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        manifest = generate(staged)
        staged.rename(dest)
    print(f"2,000 training rows and 200 test rows in {dest}.")
    print("Dataset ID:", manifest["dataset_id"])


if __name__ == "__main__":
    main()
