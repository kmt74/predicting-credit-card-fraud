"""Compare aligned T02 booster prediction CSVs using only the Python standard library."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def _read_csv(path, required_columns):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV has no header")
        missing = set(required_columns) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = {}
        for line, row in enumerate(reader, 2):
            identifier = row["id"]
            if identifier is None or not identifier.strip():
                raise ValueError(f"{path}:{line}: id must not be empty")
            if identifier in rows:
                raise ValueError(f"{path}:{line}: duplicate id {identifier!r}")
            rows[identifier] = row
    if not rows:
        raise ValueError(f"{path}: CSV has no data rows")
    return rows


def _aligned_rows(reference_ids, rows, path):
    reference = set(reference_ids)
    actual = set(rows)
    if actual != reference:
        missing = sorted(reference - actual)[:5]
        extra = sorted(actual - reference)[:5]
        raise ValueError(
            f"{path}: IDs do not match labels; missing={missing}, extra={extra}"
        )
    return [rows[identifier] for identifier in reference_ids]


def _parse_label(value, identifier):
    try:
        label = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"id {identifier!r}: label must be 0 or 1") from error
    if label not in (0.0, 1.0):
        raise ValueError(f"id {identifier!r}: label must be 0 or 1")
    return int(label)


def _parse_probability(value, identifier):
    try:
        score = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"id {identifier!r}: prediction must be a probability") from error
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(
            f"id {identifier!r}: prediction must be finite and between 0 and 1"
        )
    return score


def roc_auc(labels, scores):
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None

    ordered = sorted(zip(scores, labels), key=lambda item: item[0])
    positive_rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = (rank + rank + (end - index) - 1) / 2.0
        positive_rank_sum += average_rank * sum(
            label for _, label in ordered[index:end]
        )
        rank += end - index
        index = end
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def average_precision(labels, scores):
    positives = sum(labels)
    if not positives:
        return None

    ordered = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    true_positives = 0
    false_positives = 0
    total = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        group_positives = sum(label for _, label in ordered[index:end])
        group_negatives = end - index - group_positives
        true_positives += group_positives
        false_positives += group_negatives
        if group_positives:
            precision = true_positives / (true_positives + false_positives)
            total += group_positives / positives * precision
        index = end
    return total


def pearson(left, right):
    count = len(left)
    left_mean = math.fsum(left) / count
    right_mean = math.fsum(right) / count
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    left_sum = math.fsum(value * value for value in left_centered)
    right_sum = math.fsum(value * value for value in right_centered)
    if left_sum == 0.0 or right_sum == 0.0:
        return None
    return math.fsum(
        a * b for a, b in zip(left_centered, right_centered)
    ) / math.sqrt(left_sum * right_sum)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics(labels, scores):
    return {
        "rows": len(labels),
        "positives": sum(labels),
        "roc_auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
    }


def build_report(labels_path, predictions, segments_path=None, metadata_path=None):
    label_rows = _read_csv(labels_path, ("id", "is_fraud"))
    identifiers = list(label_rows)
    labels = [
        _parse_label(label_rows[identifier]["is_fraud"], identifier)
        for identifier in identifiers
    ]
    if not 0 < sum(labels) < len(labels):
        raise ValueError("labels must contain at least one positive and one negative")

    if len(predictions) < 2:
        raise ValueError("provide predictions for at least two models")
    model_scores = {}
    input_hashes = {
        "labels": {"file": Path(labels_path).name, "sha256": _sha256(labels_path)}
    }
    for model, path in predictions.items():
        if not model.strip():
            raise ValueError("model names must not be empty")
        prediction_rows = _read_csv(path, ("id", "is_fraud"))
        aligned = _aligned_rows(identifiers, prediction_rows, path)
        model_scores[model] = [
            _parse_probability(row["is_fraud"], identifier)
            for identifier, row in zip(identifiers, aligned)
        ]
        input_hashes[f"prediction:{model}"] = {
            "file": Path(path).name,
            "sha256": _sha256(path),
        }

    metrics = {
        model: _metrics(labels, scores)
        for model, scores in model_scores.items()
    }
    correlations = {
        left: {
            right: pearson(model_scores[left], model_scores[right])
            for right in model_scores
        }
        for left in model_scores
    }

    segment_metrics = []
    if segments_path is not None:
        segment_rows = _read_csv(segments_path, ("id",))
        aligned_segments = _aligned_rows(identifiers, segment_rows, segments_path)
        input_hashes["segments"] = {
            "file": Path(segments_path).name,
            "sha256": _sha256(segments_path),
        }
        segment_columns = [
            column for column in segment_rows[next(iter(segment_rows))]
            if column != "id"
        ]
        if not segment_columns:
            raise ValueError(f"{segments_path}: provide at least one segment column")
        for column in segment_columns:
            groups = {}
            for index, row in enumerate(aligned_segments):
                value = row[column]
                if value is None:
                    raise ValueError(
                        f"{segments_path}: missing {column!r} value for "
                        f"id {identifiers[index]!r}"
                    )
                groups.setdefault(value if value else "(missing)", []).append(index)
            for value, indices in sorted(groups.items()):
                group_labels = [labels[index] for index in indices]
                segment_metrics.append({
                    "segment": column,
                    "value": value,
                    "models": {
                        model: _metrics(
                            group_labels, [scores[index] for index in indices]
                        )
                        for model, scores in model_scores.items()
                    },
                })

    metadata = {}
    if metadata_path is not None:
        with Path(metadata_path).open(encoding="utf-8-sig") as stream:
            metadata = json.load(stream)
        if not isinstance(metadata, dict):
            raise ValueError(f"{metadata_path}: run metadata must be a JSON object")
        model_metadata = metadata.get("models", {})
        if not isinstance(model_metadata, dict):
            raise ValueError(f"{metadata_path}: 'models' must be a JSON object")
        for model in model_scores:
            details = model_metadata.get(model, {})
            if not isinstance(details, dict):
                raise ValueError(
                    f"{metadata_path}: metadata for model {model!r} must be an object"
                )
            metrics[model]["run_metadata"] = details
        input_hashes["run_metadata"] = {
            "file": Path(metadata_path).name,
            "sha256": _sha256(metadata_path),
        }
    else:
        for model in model_scores:
            metrics[model]["run_metadata"] = {}

    return {
        "schema_version": 1,
        "rows": len(labels),
        "positives": sum(labels),
        "input_hashes": input_hashes,
        "run_metadata": metadata,
        "metrics": metrics,
        "pearson_correlation": correlations,
        "segment_metrics": segment_metrics,
    }


def _parse_prediction(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("use MODEL=PATH")
    model, path = value.split("=", 1)
    if not model.strip() or not path.strip():
        raise argparse.ArgumentTypeError("use non-empty MODEL=PATH")
    return model, Path(path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare booster predictions aligned by transaction ID."
    )
    parser.add_argument("--labels", required=True, help="CSV with id,is_fraud")
    parser.add_argument(
        "--prediction", action="append", required=True, type=_parse_prediction,
        metavar="MODEL=CSV", help="repeat once per model; CSV columns: id,is_fraud",
    )
    parser.add_argument(
        "--segments", help="optional CSV with id and categorical error-group columns"
    )
    parser.add_argument(
        "--run-metadata", help="optional JSON with split, device, timing, and params"
    )
    parser.add_argument("--output", required=True, help="output comparison JSON")
    args = parser.parse_args(argv)

    predictions = dict(args.prediction)
    if len(predictions) != len(args.prediction):
        parser.error("model names in --prediction must be unique")
    report = build_report(
        args.labels, predictions, args.segments, args.run_metadata
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
