"""Pure-Python inference helper for serialized JSON logistic regression models."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def predict_probability(model: dict[str, object], record: dict[str, float | None]) -> float:
    features: list[str] = model["features"]  # type: ignore[assignment]
    medians: dict[str, float] = model["medians"]  # type: ignore[assignment]
    means: dict[str, float] = model["means"]  # type: ignore[assignment]
    stds: dict[str, float] = model["stds"]  # type: ignore[assignment]
    weights: dict[str, float] = model["weights"]  # type: ignore[assignment]
    intercept: float = float(model["intercept"])  # type: ignore[arg-type]

    z = intercept
    for feat in features:
        raw = record.get(feat)
        val = medians[feat] if raw is None or math.isnan(float(raw)) else float(raw)
        scaled = (val - means[feat]) / stds[feat]
        z += weights[feat] * scaled

    return 1.0 / (1.0 + math.exp(-z))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run JSON inference for a single record.")
    parser.add_argument("--model", type=Path, required=True, help="Path to model.json")
    parser.add_argument("--input", type=Path, required=True, help="Path to JSON record")
    args = parser.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    record = json.loads(args.input.read_text(encoding="utf-8"))
    prob = predict_probability(model, record)
    output = {
        "malignant_probability": prob,
        "predicted_class": int(prob >= 0.5),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
