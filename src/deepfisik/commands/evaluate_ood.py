"""Compare held-out ID and deliberately shifted datasets using fixed diagnostics.

Example: python evaluateRegressionOOD.py --id run/test_predictions.csv \
  --ood high_DR=high_DR/input_predictions.csv --ood blinking=blinking/input_predictions.csv \
  --out ood_evaluation.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def read_predictions(path):
    frame = pd.read_csv(path)
    required = {"sample_id", "ood_distance", "ood_p", "latent_support", "diagnostics_sha256"}
    if required - set(frame.columns) or not len(frame):
        raise ValueError(f"Missing diagnostic columns or empty file: {path}")
    if not np.isfinite(frame[["ood_distance", "ood_p"]].to_numpy()).all():
        raise ValueError("Nonfinite OOD scores")
    if frame.sample_id.duplicated().any() or frame.diagnostics_sha256.nunique() != 1:
        raise ValueError("Duplicate samples or mixed diagnostics")
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument("--ood", required=True, action="append", help="NAME=predictions.csv")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    inside = read_predictions(args.id)
    rows = []
    for item in args.ood:
        name, path = item.split("=", 1)
        outside = read_predictions(path)
        if inside.diagnostics_sha256.iloc[0] != outside.diagnostics_sha256.iloc[0]:
            raise ValueError("ID and OOD scores must use the SAME saved diagnostics")
        if set(inside.sample_id) & set(outside.sample_id):
            raise ValueError("ID/OOD samples overlap")
        labels = np.r_[np.zeros(len(inside)), np.ones(len(outside))]
        scores = np.r_[inside.ood_distance, outside.ood_distance]
        row = dict(shift=name, n_id=len(inside), n_ood=len(outside),
                   auroc=roc_auc_score(labels, scores),
                   auprc=average_precision_score(labels, scores))
        for threshold in (.05, .01):
            row[f"ID_false_warning_p_le_{threshold}"] = float((inside.ood_p <= threshold).mean())
            row[f"OOD_detection_p_le_{threshold}"] = float((outside.ood_p <= threshold).mean())
        rows.append(row)
    out = Path(args.out)
    if out.exists():
        raise ValueError(f"Refusing to replace existing results: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
