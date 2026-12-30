"""Reproducible KNN experiment on the UCI Cleveland benchmark, using Python 3.10+."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import statistics as stats
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/45/heart%2Bdisease.zip"
MEMBER = "processed.cleveland.data"
SHA256 = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
FEATURES = ("age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal")
NUMERIC = {"age", "trestbps", "chol", "thalach", "oldpeak", "ca"}
LEVELS = {
    "sex": (0, 1), "cp": (1, 2, 3, 4), "fbs": (0, 1),
    "restecg": (0, 1, 2), "exang": (0, 1), "slope": (1, 2, 3), "thal": (3, 6, 7),
}
K_VALUES = (1, 3, 5, 7, 9, 11, 15, 21, 31)


def load_data(path=None):
    """Read only the processed Cleveland file. Never extract the archive to disk."""
    if path is None:
        with urllib.request.urlopen(URL, timeout=30) as response:
            archive = response.read(2_000_000)
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            if bundle.getinfo(MEMBER).file_size > 100_000:
                raise ValueError("Unexpected file size")
            raw = bundle.read(MEMBER)
    else:
        raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Expected the original, unmodified UCI processed.cleveland.data file")
    return parse_csv(raw.decode("ascii"))


def parse_csv(text):
    rows = []
    for number, fields in enumerate(csv.reader(io.StringIO(text)), 1):
        if not fields:
            continue
        if len(fields) != 14:
            raise ValueError(f"Line {number} must have 14 columns")
        values = []
        for feature, value in zip(FEATURES, fields[:-1], strict=True):
            if value.strip() == "?":
                values.append(None)
                continue
            x = float(value)
            if not math.isfinite(x) or (feature in LEVELS and x not in LEVELS[feature]):
                raise ValueError(f"Invalid {feature} at line {number}")
            values.append(x)
        target = float(fields[-1])
        if target not in (0, 1, 2, 3, 4):
            raise ValueError(f"Invalid target at line {number}")
        rows.append((tuple(values), int(target > 0)))
    if not rows:
        raise ValueError("Empty dataset")
    return rows


def fit_encoder(training):
    """Learn imputation and scaling on this training partition only."""
    columns = list(zip(*(features for features, _ in training), strict=True))
    parameters = {}
    for name, column in zip(FEATURES, columns, strict=True):
        known = [v for v in column if v is not None]
        if not known:
            raise ValueError(f"No training values for {name}")
        if name in NUMERIC:
            fill = stats.median(known)
            filled = [fill if v is None else v for v in column]
            parameters[name] = (fill, stats.mean(filled), stats.pstdev(filled) or 1)
        else:
            parameters[name] = stats.mode(known)

    def encode(values):
        vector = []
        for name, x in zip(FEATURES, values, strict=True):
            if name in NUMERIC:
                fill, mean, scale = parameters[name]
                vector.append(((fill if x is None else x) - mean) / scale)
            else:
                category = parameters[name] if x is None else x
                vector.extend(int(category == code) for code in LEVELS[name])
        return tuple(vector)

    return encode


def stratified_folds(rows, n, seed):
    """Shuffle each class separately and deal examples round-robin."""
    groups = [[row for row in rows if row[1] == label] for label in (0, 1)]
    if n < 2 or min(map(len, groups)) < n:
        raise ValueError("Each fold needs at least one example of each class")
    rng = random.Random(seed)
    folds = [[] for _ in range(n)]
    for group in groups:
        rng.shuffle(group)
        for i, row in enumerate(group):
            folds[i % n].append(row)
    for fold in folds:
        rng.shuffle(fold)
    return folds


def classify(training, queries, ks):
    """Sort neighbours once per query and reuse the order for every candidate k."""
    if not ks or any(k <= 0 or k % 2 == 0 or k > len(training) for k in ks):
        raise ValueError("Each k must be positive, odd and no greater than training size")
    encode = fit_encoder(training)
    points = [(encode(x), y) for x, y in training]
    predictions = {k: [] for k in ks}
    for query in queries:
        vector = encode(query)
        # A stable distance sort breaks equal distances by shuffled training order.
        neighbours = sorted(points, key=lambda point: math.dist(point[0], vector))
        votes = 0
        for rank, (_, label) in enumerate(neighbours[:max(ks)], 1):
            votes += label
            if rank in predictions:
                predictions[rank].append(int(2 * votes > rank))
    return predictions


def metrics(actual, predicted):
    if not actual or any(x not in (0, 1) for x in [*actual, *predicted]):
        raise ValueError("Expected nonempty binary labels")
    counts = Counter(zip(actual, predicted, strict=True))
    tn, fp, fn, tp = (counts[pair] for pair in ((0, 0), (0, 1), (1, 0), (1, 1)))
    if not (tp + fn and tn + fp):
        raise ValueError("Balanced accuracy requires both classes")
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / len(actual),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": recall, "specificity": specificity,
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def tune(training, seed):
    folds = stratified_folds(training, 5, seed)
    scores = {k: [] for k in K_VALUES}
    for i, validation in enumerate(folds):
        fit = [row for j, part in enumerate(folds) if j != i for row in part]
        x_val, y_val = zip(*validation)
        for k, labels in classify(fit, x_val, K_VALUES).items():
            scores[k].append(metrics(y_val, labels)["balanced_accuracy"])
    means = {k: stats.mean(values) for k, values in scores.items()}
    # Choose the smaller k when validation scores are identical.
    best = max(means, key=lambda k: (means[k], -k))
    return best, means


def evaluate(rows, seed=42):
    test, *rest = stratified_folds(rows, 5, seed)
    training = [row for part in rest for row in part]
    k, scores = tune(training, seed + 1)
    x_test, y_test = zip(*test)
    prediction = classify(training, x_test, [k])[k]
    majority = stats.mode(y for _, y in training)
    return {
        "seed": seed,
        "rows": len(rows), "train_rows": len(training), "test_rows": len(test),
        "missing": {name: sum(x[i] is None for x, _ in rows)
                    for i, name in enumerate(FEATURES) if any(x[i] is None for x, _ in rows)},
        "validation_balanced_accuracy": scores,
        "selected_k": k,
        "test": metrics(y_test, prediction),
        "majority_baseline": metrics(y_test, [majority] * len(test)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Local original UCI file for offline runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    try:
        results = evaluate(load_data(args.data), args.seed)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        parser.error(f"Data error: {error}. See README.md for offline instructions.")
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Training: {results['train_rows']}   Test: {results['test_rows']}   k: {results['selected_k']}")
    for label, key in [("KNN", "test"), ("Majority baseline", "majority_baseline")]:
        m = results[key]
        print(f"{label}: accuracy {m['accuracy']:.1%}, balanced accuracy {m['balanced_accuracy']:.1%}")
    print(f"Aggregate results saved to {args.output}")


if __name__ == "__main__":
    main()
