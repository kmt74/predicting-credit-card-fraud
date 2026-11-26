#!/usr/bin/env python3
"""Run a reproducible, preliminary ensemble comparison on a completed V4 bank."""

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split


MODEL_NAMES = [
    "v4_glm",
    "v4_lightgbm",
    "v4_xgboost",
    "v4_catboost",
    "v4_mlp128",
    "v4_mlp512",
]
STORED_CANDIDATES = [
    "a0.0|single::v3_lightgbm",
    "a0.0|logistic_logit",
    "a0.0|logistic_rank",
    "a0.0|extra_trees",
    "a0.5|logistic_rank",
    "a1.0|logistic_logit",
]
REQUIRED_FILES = [
    "oof_fit_v4.csv",
    "select_predictions.csv",
    "audit_predictions.csv",
    "frozen_selection.json",
    "status.json",
]
SEED = 20261126


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_archive_prefix(archive):
    with zipfile.ZipFile(archive) as source:
        names = set(source.namelist())
        prefixes = set()
        for name in names:
            if not name.endswith("/status.json"):
                continue
            prefix = name[: -len("status.json")]
            if all(prefix + item in names for item in REQUIRED_FILES[:-1]):
                prefixes.add(prefix)
    if len(prefixes) != 1:
        min_depth = min((len(Path(prefix.rstrip("/")).parts) for prefix in prefixes), default=None)
        canonical = {
            prefix
            for prefix in prefixes
            if len(Path(prefix.rstrip("/")).parts) == min_depth
        }
        if len(canonical) != 1:
            raise ValueError(f"Expected exactly one canonical V4 run in {archive}; found {len(canonical)}")
        return canonical.pop()
    return prefixes.pop()


def read_input(source_path):
    if source_path.is_dir():
        root = source_path
        status = json.loads((root / "status.json").read_text(encoding="utf-8"))
        frozen = json.loads((root / "frozen_selection.json").read_text(encoding="utf-8"))

        def read_csv(name, columns):
            return pd.read_csv(root / name, usecols=columns)

        fit, select, audit = read_prediction_frames(read_csv)
        fingerprint = None
    elif source_path.is_file() and zipfile.is_zipfile(source_path):
        with zipfile.ZipFile(source_path) as source:
            prefix = find_archive_prefix(source_path)
            status = json.loads(source.read(prefix + "status.json"))
            frozen = json.loads(source.read(prefix + "frozen_selection.json"))

            def read_csv(name, columns):
                with source.open(prefix + name) as stream:
                    return pd.read_csv(stream, usecols=columns)

            fit, select, audit = read_prediction_frames(read_csv)
        fingerprint = sha256_file(source_path)
    else:
        raise FileNotFoundError(f"Input must be a V4 output directory or zip archive: {source_path}")

    if status.get("status") != "COMPLETE":
        raise ValueError(f"Expected V4 COMPLETE output; got {status.get('status')!r}")

    return fit, select, audit, frozen, status, fingerprint


def read_prediction_frames(read_csv):
    fit = read_csv("oof_fit_v4.csv", ["id", "is_fraud", *MODEL_NAMES])
    prediction_columns = [
        "id",
        "is_fraud",
        *[f"a0.0|single::{name}" for name in MODEL_NAMES],
        *STORED_CANDIDATES,
    ]
    select = read_csv("select_predictions.csv", prediction_columns)
    audit = read_csv("audit_predictions.csv", prediction_columns)
    return fit, select, audit


def safe_logit(values):
    return logit(np.clip(np.asarray(values, dtype=float), 1e-7, 1 - 1e-7))


def rank_map(reference, values):
    reference = np.asarray(reference, dtype=float)
    values = np.asarray(values, dtype=float)
    mapped = np.empty_like(values)
    for column in range(reference.shape[1]):
        sorted_reference = np.sort(reference[:, column])
        lower = np.searchsorted(sorted_reference, values[:, column], side="left")
        upper = np.searchsorted(sorted_reference, values[:, column], side="right")
        ranks = (0.5 * (lower + upper) + 0.5) / (len(sorted_reference) + 1)
        mapped[:, column] = safe_logit(ranks)
    return mapped


def metric_row(split, candidate, y, score, bank, method, params, inner_auc=None):
    score = np.asarray(score, dtype=float)
    if not np.isfinite(score).all():
        raise FloatingPointError(f"{split} predictions for {candidate} contain non-finite values")
    return {
        "split": split,
        "candidate": candidate,
        "bank": bank,
        "method": method,
        "auc": float(roc_auc_score(y, score)),
        "ap": float(average_precision_score(y, score)),
        "inner_validation_auc": inner_auc,
        "parameters": json.dumps(params, sort_keys=True),
    }


def linear_score(model, values):
    scores = np.sum(np.asarray(values) * model.coef_[0], axis=1) + model.intercept_[0]
    if not np.isfinite(scores).all():
        raise FloatingPointError("Fitted logistic model produced non-finite scores")
    return scores


def weighted_sum(matrix, weights):
    return np.sum(np.asarray(matrix) * np.asarray(weights)[None, :], axis=1)


def validate_frames(fit, select, audit):
    for name, frame in [("FIT OOF", fit), ("SELECT", select), ("AUDIT", audit)]:
        if not frame["id"].is_unique:
            raise ValueError(f"{name} contains duplicate IDs")
        if frame["is_fraud"].isna().any() or frame["is_fraud"].nunique() != 2:
            raise ValueError(f"{name} must contain both non-missing target classes")
        if not frame.drop(columns=["id", "is_fraud"]).notna().all().all():
            raise ValueError(f"{name} contains missing prediction values")
        values = frame.drop(columns=["id", "is_fraud"]).to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite predictions")
        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name} contains predictions outside [0, 1]")

    fit_ids, select_ids, audit_ids = (set(frame["id"]) for frame in (fit, select, audit))
    if fit_ids & select_ids or fit_ids & audit_ids or select_ids & audit_ids:
        raise ValueError("FIT OOF, SELECT, and AUDIT IDs must be disjoint")


def constrained_weights(seed, columns):
    rng = np.random.default_rng(seed)
    random_weights = rng.dirichlet(np.ones(columns), size=20 - columns - 1)
    return np.vstack(
        [np.eye(columns), np.full((1, columns), 1 / columns), random_weights]
    )


def tune_greedy(train_matrix, train_y, valid_matrix, valid_y, max_steps=20):
    current_train = np.zeros(len(train_y), dtype=float)
    current_valid = np.zeros(len(valid_y), dtype=float)
    counts = np.zeros(train_matrix.shape[1], dtype=int)
    best_auc, best_step = -np.inf, None
    for step in range(1, max_steps + 1):
        candidate_aucs = [
            roc_auc_score(train_y, current_train + train_matrix[:, j])
            for j in range(train_matrix.shape[1])
        ]
        chosen = int(np.argmax(candidate_aucs))
        current_train += train_matrix[:, chosen]
        current_valid += valid_matrix[:, chosen]
        counts[chosen] += 1
        valid_auc = roc_auc_score(valid_y, current_valid / step)
        if valid_auc > best_auc:
            best_auc, best_step = float(valid_auc), step
    return best_step, best_auc, counts


def fit_greedy(matrix, target, steps):
    current = np.zeros(len(target), dtype=float)
    counts = np.zeros(matrix.shape[1], dtype=int)
    for _ in range(steps):
        candidate_aucs = [
            roc_auc_score(target, current + matrix[:, j])
            for j in range(matrix.shape[1])
        ]
        chosen = int(np.argmax(candidate_aucs))
        current += matrix[:, chosen]
        counts[chosen] += 1
    return counts / counts.sum(), counts


def run(source_path, output_path):
    started = time.perf_counter()
    fit, select, audit, frozen, status, input_hash = read_input(source_path)
    validate_frames(fit, select, audit)
    labels = fit["is_fraud"].to_numpy(dtype=np.int8)
    fit_matrix = fit[MODEL_NAMES].to_numpy(dtype=float)
    select_labels = select["is_fraud"].to_numpy(dtype=np.int8)
    audit_labels = audit["is_fraud"].to_numpy(dtype=np.int8)
    select_matrix = select[[f"a0.0|single::{name}" for name in MODEL_NAMES]].to_numpy(dtype=float)
    audit_matrix = audit[[f"a0.0|single::{name}" for name in MODEL_NAMES]].to_numpy(dtype=float)

    train_ix, valid_ix = train_test_split(
        np.arange(len(labels)),
        test_size=0.2,
        random_state=SEED,
        stratify=labels,
    )
    train_y, valid_y = labels[train_ix], labels[valid_ix]
    train_prob, valid_prob = fit_matrix[train_ix], fit_matrix[valid_ix]
    train_logit, valid_logit = safe_logit(train_prob), safe_logit(valid_prob)
    train_rank = rank_map(train_prob, train_prob)
    valid_rank = rank_map(train_prob, valid_prob)

    validation_scores = {
        name: valid_prob[:, j] for j, name in enumerate(MODEL_NAMES)
    }
    validation_scores["equal_probability_mean"] = valid_prob.mean(axis=1)
    validation_scores["equal_logit_mean"] = expit(valid_logit.mean(axis=1))
    validation_scores["equal_rank_logit_mean"] = expit(valid_rank.mean(axis=1))
    inner_auc = {
        name: float(roc_auc_score(valid_y, score))
        for name, score in validation_scores.items()
    }
    best_single = max(MODEL_NAMES, key=lambda name: inner_auc[name])

    weight_grid = constrained_weights(SEED, len(MODEL_NAMES))
    blend_params = {}
    for space, validation_matrix in [
        ("probability", valid_prob),
        ("rank_logit", valid_rank),
    ]:
        aucs = np.array(
            [roc_auc_score(valid_y, weighted_sum(validation_matrix, w)) for w in weight_grid]
        )
        best_index = int(np.argmax(aucs))
        blend_params[space] = {
            "weights": weight_grid[best_index].tolist(),
            "inner_validation_auc": float(aucs[best_index]),
            "candidate_count": len(weight_grid),
            "grid": "one-hot members, equal weights, and seeded Dirichlet simplex samples",
        }

    greedy_steps, greedy_auc, _ = tune_greedy(
        train_rank, train_y, valid_rank, valid_y
    )
    greedy_weights, greedy_counts = fit_greedy(
        rank_map(fit_matrix, fit_matrix), labels, greedy_steps
    )
    greedy_params = {
        "steps": int(greedy_steps),
        "weights": greedy_weights.tolist(),
        "selection_counts": greedy_counts.tolist(),
        "inner_validation_auc": greedy_auc,
    }

    selected_logistic = {}
    for space, train_x, valid_x in [
        ("logit", train_logit, valid_logit),
        ("rank_logit", train_rank, valid_rank),
    ]:
        candidates = []
        for c_value in [0.01, 0.1, 1.0]:
            model = LogisticRegression(C=c_value, solver="liblinear", max_iter=1000)
            model.fit(train_x, train_y)
            score = linear_score(model, valid_x)
            candidates.append((roc_auc_score(valid_y, score), c_value))
        best_auc, best_c = max(candidates, key=lambda item: item[0])
        selected_logistic[space] = {
            "C": best_c,
            "inner_validation_auc": float(best_auc),
        }

    et_profiles = [
        {"name": "extratrees_d5_l64", "max_depth": 5, "min_samples_leaf": 64},
        {"name": "extratrees_d8_l256", "max_depth": 8, "min_samples_leaf": 256},
    ]
    selected_extra_trees = {}
    for profile in et_profiles:
        model = ExtraTreesClassifier(
            n_estimators=100,
            max_depth=profile["max_depth"],
            min_samples_leaf=profile["min_samples_leaf"],
            max_features=1.0,
            n_jobs=2,
            random_state=SEED,
        )
        model.fit(train_logit, train_y)
        score = model.predict_proba(valid_logit)[:, 1]
        selected_extra_trees[profile["name"]] = {
            **profile,
            "inner_validation_auc": float(roc_auc_score(valid_y, score)),
        }

    full_rank = rank_map(fit_matrix, fit_matrix)
    select_rank = rank_map(fit_matrix, select_matrix)
    audit_rank = rank_map(fit_matrix, audit_matrix)
    select_logit = safe_logit(select_matrix)
    audit_logit = safe_logit(audit_matrix)
    selected_predictions = {}
    audit_predictions = {}
    candidate_params = {}

    for j, name in enumerate(MODEL_NAMES):
        candidate = f"single::{name}"
        selected_predictions[candidate] = select_matrix[:, j]
        audit_predictions[candidate] = audit_matrix[:, j]
        candidate_params[candidate] = {"model": name}

    for name, select_score, audit_score in [
        ("equal_probability_mean", select_matrix.mean(axis=1), audit_matrix.mean(axis=1)),
        ("equal_logit_mean", expit(select_logit.mean(axis=1)), expit(audit_logit.mean(axis=1))),
        ("equal_rank_logit_mean", expit(select_rank.mean(axis=1)), expit(audit_rank.mean(axis=1))),
    ]:
        selected_predictions[name] = select_score
        audit_predictions[name] = audit_score
        candidate_params[name] = {}

    for space, select_x, audit_x in [
        ("probability", select_matrix, audit_matrix),
        ("rank_logit", select_rank, audit_rank),
    ]:
        name = f"constrained_{space}"
        weights = np.asarray(blend_params[space]["weights"])
        selected_predictions[name] = weighted_sum(select_x, weights)
        audit_predictions[name] = weighted_sum(audit_x, weights)
        candidate_params[name] = blend_params[space]

    selected_predictions["greedy_rank_logit"] = weighted_sum(select_rank, greedy_weights)
    audit_predictions["greedy_rank_logit"] = weighted_sum(audit_rank, greedy_weights)
    candidate_params["greedy_rank_logit"] = greedy_params

    for space, train_x, select_x, audit_x in [
        ("logit", safe_logit(fit_matrix), select_logit, audit_logit),
        ("rank_logit", full_rank, select_rank, audit_rank),
    ]:
        c_value = selected_logistic[space]["C"]
        model = LogisticRegression(C=c_value, solver="liblinear", max_iter=1000)
        model.fit(train_x, labels)
        name = f"logistic_{space}"
        selected_predictions[name] = linear_score(model, select_x)
        audit_predictions[name] = linear_score(model, audit_x)
        candidate_params[name] = selected_logistic[space]

    for profile in et_profiles:
        name = profile["name"]
        model = ExtraTreesClassifier(
            n_estimators=100,
            max_depth=profile["max_depth"],
            min_samples_leaf=profile["min_samples_leaf"],
            max_features=1.0,
            n_jobs=2,
            random_state=SEED,
        )
        model.fit(safe_logit(fit_matrix), labels)
        selected_predictions[name] = model.predict_proba(select_logit)[:, 1]
        audit_predictions[name] = model.predict_proba(audit_logit)[:, 1]
        candidate_params[name] = selected_extra_trees[name]

    for candidate in STORED_CANDIDATES:
        name = f"stored_full_bank::{candidate}"
        selected_predictions[name] = select[candidate].to_numpy(dtype=float)
        audit_predictions[name] = audit[candidate].to_numpy(dtype=float)
        candidate_params[name] = {
            "source": "V4 stored full bank (includes upstream V3 prediction streams)",
            "candidate": candidate,
        }

    metrics = []
    for split_name, target, predictions in [
        ("SELECT", select_labels, selected_predictions),
        ("AUDIT", audit_labels, audit_predictions),
    ]:
        for name, score in predictions.items():
            if name.startswith("stored_full_bank::"):
                bank, method = "V4 stored full bank", name.split("::", 1)[1]
                params, inner = candidate_params[name], None
            else:
                bank, method = "V4-only six-model bank", name
                params = candidate_params[name]
                inner = params.get("inner_validation_auc")
            metrics.append(metric_row(split_name, name, target, score, bank, method, params, inner))

    ablations = []
    for split_name, target, matrix, rank_matrix in [
        ("SELECT", select_labels, select_matrix, select_rank),
        ("AUDIT", audit_labels, audit_matrix, audit_rank),
    ]:
        full_mean = matrix.mean(axis=1)
        full_greedy = weighted_sum(rank_matrix, greedy_weights)
        for j, model_name in enumerate(MODEL_NAMES):
            keep = np.arange(len(MODEL_NAMES)) != j
            without_mean = matrix[:, keep].mean(axis=1)
            remaining_weights = greedy_weights[keep]
            remaining_weights = (
                remaining_weights / remaining_weights.sum()
                if remaining_weights.sum() > 0
                else np.full(keep.sum(), 1 / keep.sum())
            )
            without_greedy = weighted_sum(rank_matrix[:, keep], remaining_weights)
            for candidate, full, reduced in [
                ("equal_probability_mean", full_mean, without_mean),
                ("greedy_rank_logit", full_greedy, without_greedy),
            ]:
                ablations.append(
                    {
                        "split": split_name,
                        "candidate": candidate,
                        "dropped_model": model_name,
                        "full_auc": float(roc_auc_score(target, full)),
                        "drop_one_auc": float(roc_auc_score(target, reduced)),
                        "delta_auc": float(
                            roc_auc_score(target, reduced) - roc_auc_score(target, full)
                        ),
                    }
                )

    output_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(output_path / "T06_V4_METHOD_METRICS.csv", index=False)
    pd.DataFrame(ablations).to_csv(output_path / "T06_V4_DROP_ONE.csv", index=False)
    summary = {
        "input": str(source_path.resolve()),
        "input_sha256": input_hash,
        "run_key": status.get("run_key"),
        "status": status.get("status"),
        "frozen_v4_candidate": frozen.get("selected"),
        "frozen_v4_anchor": frozen.get("anchor"),
        "fit_rows": len(fit),
        "fit_positive_rows": int(labels.sum()),
        "select_rows": len(select),
        "select_positive_rows": int(select_labels.sum()),
        "audit_rows": len(audit),
        "audit_positive_rows": int(audit_labels.sum()),
        "model_names": MODEL_NAMES,
        "inner_split": {
            "method": "stratified random FIT-OOF holdout",
            "validation_fraction": 0.2,
            "seed": SEED,
            "train_rows": len(train_ix),
            "validation_rows": len(valid_ix),
            "train_positive_rows": int(train_y.sum()),
            "validation_positive_rows": int(valid_y.sum()),
        },
        "best_single_inner_validation": best_single,
        "inner_validation_auc": inner_auc,
        "constrained_blends": blend_params,
        "greedy_rank_logit": greedy_params,
        "logistic": selected_logistic,
        "extra_trees": selected_extra_trees,
        "runtime_seconds": time.perf_counter() - started,
        "limitations": [
            "This is a V4 historical-bank POC, not the T05 bank required for final T06.",
            "New methods use six V4 OOF base streams only; stored V4 controls use the full V3+V4 bank and are not same-bank algorithm comparisons.",
            "AUDIT is reused historical development data and must not be treated as an independent test.",
            "No new base models or Kaggle submissions were produced.",
            "The 20-weight simplex grid is a bounded exploratory search, not an exhaustive optimizer.",
        ],
    }
    (output_path / "T06_V4_POC_CONFIG.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(pd.DataFrame(metrics).query("split == 'SELECT'").sort_values("auc", ascending=False).to_string(index=False))
    print(f"\nOutputs: {output_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("ver4_output.zip"))
    parser.add_argument("--output", type=Path, default=Path("reports/results/V4/T06_POC"))
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
