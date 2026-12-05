"""Prepare and verify the Wisconsin Breast Cancer Diagnostic CSV dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataset(output_csv: Path) -> dict[str, object]:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    # In sklearn load_breast_cancer: 0 = malignant, 1 = benign.
    # Define explicit medical risk target: 1 = malignant, 0 = benign.
    df["malignant"] = (df["target"] == 0).astype(int)
    df = df.drop(columns=["target"])
    df.to_csv(output_csv, index=False, lineterminator="\n")

    checksum = sha256_file(output_csv)
    meta = {
        "path": str(output_csv),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "malignant_count": int(df["malignant"].sum()),
        "benign_count": int((df["malignant"] == 0).sum()),
        "sha256": checksum,
    }
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export WDBC dataset to CSV with SHA-256.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/breast_cancer.csv"),
        help="Destination CSV path.",
    )
    args = parser.parse_args()
    meta = prepare_dataset(args.output)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
