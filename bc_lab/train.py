"""Reproducible training and verification script for Breast Cancer classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from bc_lab.predict import predict_probability


def train_and_evaluate(
    data_csv: Path,
    config_path: Path,
    seed: int,
    results_dir: Path,
    models_dir: Path,
) -> dict[str, object]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    features: list[str] = cfg["features"]
    target_col: str = cfg["target_column"]
    test_size: float = float(cfg["test_size"])
    logreg_c: float = float(cfg["logreg_c"])
    max_iter: int = int(cfg["max_iter"])

    df = pd.read_csv(data_csv)
    X = df[features].copy()
    y = df[target_col].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    clf = LogisticRegression(C=logreg_c, max_iter=max_iter, random_state=seed)
    clf.fit(X_train_scaled, y_train)

    y_prob = clf.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    roc_auc = float(roc_auc_score(y_test, y_prob))
    accuracy = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))

    model_payload = {
        "model_type": "logistic_regression",
        "seed": seed,
        "features": features,
        "medians": {f: float(v) for f, v in zip(features, imputer.statistics_)},
        "means": {f: float(v) for f, v in zip(features, scaler.mean_)},
        "stds": {f: float(v) for f, v in zip(features, scaler.scale_)},
        "weights": {f: float(v) for f, v in zip(features, clf.coef_[0])},
        "intercept": float(clf.intercept_[0]),
    }

    # Verify standalone JSON inference matches scikit-learn on the first test patient
    sample_row = X_test.iloc[0].to_dict()
    sample_true = int(y_test[0])
    sample_prob_sklearn = float(y_prob[0])
    sample_prob_json = predict_probability(model_payload, sample_row)
    max_diff = abs(sample_prob_sklearn - sample_prob_json)
    if max_diff > 1e-10:
        raise RuntimeError(
            f"JSON inference mismatch: sklearn={sample_prob_sklearn}, json={sample_prob_json}"
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    (models_dir / "model.json").write_text(
        json.dumps(model_payload, indent=2) + "\n", encoding="utf-8"
    )

    metrics = {
        "roc_auc": roc_auc,
        "accuracy": accuracy,
        "f1_score": f1,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "features_count": int(len(features)),
        "seed": int(seed),
        "sample_probability": sample_prob_json,
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    sample_prediction = {
        "input_features": {k: float(v) for k, v in sample_row.items()},
        "true_label": sample_true,
        "malignant_probability": sample_prob_json,
        "predicted_class": int(sample_prob_json >= 0.5),
        "sklearn_abs_diff": float(max_diff),
    }
    (results_dir / "sample_prediction.json").write_text(
        json.dumps(sample_prediction, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WDBC logistic regression baseline.")
    parser.add_argument("--data", type=Path, required=True, help="Input CSV dataset")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline.json"),
        help="JSON pipeline config",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--results-dir", type=Path, required=True, help="Output results dir")
    parser.add_argument("--models-dir", type=Path, required=True, help="Output models dir")
    args = parser.parse_args()

    metrics = train_and_evaluate(
        data_csv=args.data,
        config_path=args.config,
        seed=args.seed,
        results_dir=args.results_dir,
        models_dir=args.models_dir,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
