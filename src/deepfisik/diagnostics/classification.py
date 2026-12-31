"""Temperature-scaled class probabilities, conformal sets and latent kNN OOD."""
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from deepfisik.data.provenance import checkpoint_digest
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.neighbors import NearestNeighbors

from deepfisik.diagnostics.common import (matrix, conformal_quantile, assert_disjoint_ids,
                               fit_embedding_scaler, knn_ood_report)
from deepfisik.data.splits import split_counts, validate_splits

CLASS_NAMES = ("monomers", "dimers", "trimers", "tetramers")


def class_indices(labels, n_classes=4):
    """Validate scalar IDs, [N,1] IDs, or [N,K] hard one-hot labels."""
    y = np.asarray(labels)
    if y.ndim == 0:
        y = y.reshape(1)
    if y.ndim == 2 and y.shape[1] == n_classes:
        if not np.isfinite(y).all() or not np.isin(y, [0, 1]).all() or not (y.sum(1) == 1).all():
            raise ValueError("Expected hard one-hot class labels")
        y = y.argmax(axis=1)
    elif y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or len(y) == 0 or not np.isfinite(y).all():
        raise ValueError("Class labels must be a nonempty finite vector")
    if not np.equal(y, np.floor(y)).all() or (y < 0).any() or (y >= n_classes).any():
        raise ValueError(f"Class IDs must be integers from 0 to {n_classes - 1}")
    return y.astype(np.int64)


def probabilities(logits, temperature=1.):
    logits = matrix(logits, "logits")
    if not np.isfinite(temperature) or temperature <= 0 or logits.shape[1] < 2:
        raise ValueError("Need positive temperature and at least two logits")
    scaled = logits / temperature
    return np.exp(scaled - logsumexp(scaled, axis=1, keepdims=True))


def nll(logits, labels, temperature=1.):
    logits = matrix(logits, "logits")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    y = class_indices(labels, logits.shape[1])
    if len(y) != len(logits):
        raise ValueError("Logit/label row counts differ")
    scaled = logits / temperature
    return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(y)), y]))


def fit_temperature(logits, labels):
    logits = matrix(logits, "validation logits")
    labels = class_indices(labels, logits.shape[1])
    result = minimize_scalar(lambda log_t: nll(logits, labels, np.exp(log_t)),
                             bounds=(np.log(.05), np.log(100.)), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization did not converge")
    # T=1 remains a candidate so validation NLL never worsens numerically.
    candidate = float(np.exp(result.x))
    return candidate if nll(logits, labels, candidate) < nll(logits, labels) else 1.


def sample_class_rows(labels, per_class, seed=42):
    """Choose exactly per_class distinct graphs of each known state before splitting."""
    y = class_indices(labels)
    if not isinstance(per_class, (int, np.integer)) or per_class < 1:
        raise ValueError("samples-per-class must be positive, or use 0 to select all.")
    selected = []
    for label, name in enumerate(CLASS_NAMES):
        rows = np.flatnonzero(y == label)
        if len(rows) < per_class:
            raise ValueError(f"{name}: requested {per_class} graphs but found {len(rows)}. "
                             "Choose a smaller --samples-per-class, or use 0 for all.")
        # Match the original seed-42 shuffle of each numerically sorted class folder.
        np.random.default_rng(seed).shuffle(rows)
        selected.extend(rows[:per_class])
    return np.asarray(selected, dtype=np.int64)


def stratified_splits(labels, seed=50, groups=None, n_classes=4, fractions=(.80, .05, .10, .05)):
    """Partition independent groups within each oligomer class."""
    y = class_indices(labels, n_classes)
    groups = np.asarray([str(i) for i in range(len(y))] if groups is None else groups, dtype=str)
    if len(groups) != len(y):
        raise ValueError("One group ID is required per graph")
    group_classes = {}
    for group, label in zip(groups, y):
        previous = group_classes.setdefault(group, int(label))
        if previous != label:
            raise ValueError("A group cannot have multiple oligomer classes")
    rng = np.random.default_rng(seed)
    splits = {name: [] for name in ("train", "validation", "calibration", "test")}
    for label in range(n_classes):
        unique = np.asarray(sorted(g for g, k in group_classes.items() if k == label))
        shuffled = rng.permutation(unique)
        if fractions is None:
            if len(unique) < 10:
                raise ValueError(f"Class {label} needs at least 10 independent simulations. "
                                 "For a quick test run deepfisik demo.")
            counts = [max(1, int(len(unique) * f)) for f in (.80, .05, .10, .05)]
            counts[0] += len(unique) - sum(counts)
        else:
            counts = split_counts(len(unique), fractions)
        start = 0
        for name, count in zip(splits, counts):
            take = shuffled[start:start + count]
            splits[name].extend(np.flatnonzero(np.isin(groups, take)).tolist())
            start += count
    for name in splits:
        splits[name].sort()
    validate_splits(splits, len(y), groups)
    return splits


class ClassificationDiagnostics:
    """Separate confidence calibration, prediction-set coverage, and OOD warning.

    Train embeddings define the distance; validation fits temperature; an
    independent calibration set fits class-conditional LAC (1-p_true) and OOD
    tail ranks. Set coverage assumes exchangeability WITHIN each true class;
    it is not a guarantee on OOD data or conditional on a predicted class.
    """
    def __init__(self, k=10, alpha=.1, class_names=CLASS_NAMES,
                 warning_alpha=.05, unsupported_alpha=.01):
        if int(k) != k or k < 1 or not 0 < alpha < 1:
            raise ValueError("Invalid neighbor count or alpha")
        if len(class_names) < 2 or len(set(class_names)) != len(class_names):
            raise ValueError("Class names must be distinct")
        if not 0 < unsupported_alpha < warning_alpha < 1:
            raise ValueError("Invalid OOD thresholds")
        self.config = dict(k=int(k), alpha=float(alpha), class_names=list(class_names),
                           warning_alpha=float(warning_alpha), unsupported_alpha=float(unsupported_alpha))

    def _transform(self, z):
        return (matrix(z, "embeddings", len(self.mean)) - self.mean) / self.std

    def _build_neighbors(self):
        self.reference_nn = NearestNeighbors(n_neighbors=self.config["k"]).fit(self.reference)

    def fit(self, reference_z, validation_logits, validation_labels,
            calibration_z, calibration_logits, calibration_labels, *,
            reference_ids, validation_ids, calibration_ids, metadata=None):
        k_classes = len(self.config["class_names"])
        ref = matrix(reference_z, "reference embeddings")
        val_logits = matrix(validation_logits, "validation logits", k_classes)
        cal = matrix(calibration_z, "calibration embeddings", ref.shape[1])
        cal_logits = matrix(calibration_logits, "calibration logits", k_classes)
        val_y = class_indices(validation_labels, k_classes)
        cal_y = class_indices(calibration_labels, k_classes)
        if not len(val_logits) == len(val_y) == len(validation_ids):
            raise ValueError("Validation row counts differ")
        if not len(cal) == len(cal_logits) == len(cal_y) == len(calibration_ids):
            raise ValueError("Calibration row counts differ")
        if len(ref) != len(reference_ids) or self.config["k"] > len(ref):
            raise ValueError("Invalid reference rows or neighbor count")
        if set(val_y) != set(range(k_classes)) or set(cal_y) != set(range(k_classes)):
            raise ValueError("Validation and calibration must each represent every trained class")
        assert_disjoint_ids(reference=reference_ids, validation=validation_ids, calibration=calibration_ids)
        self.temperature = fit_temperature(val_logits, val_y)
        self.mean, self.std = fit_embedding_scaler(ref)
        self.reference = self._transform(ref)
        self.reference_ids = np.asarray(reference_ids, dtype=str)
        self.validation_ids = np.asarray(validation_ids, dtype=str)
        self.calibration_ids = np.asarray(calibration_ids, dtype=str)
        self._build_neighbors()
        self.calibration_distances = np.sort(self.reference_nn.kneighbors(self._transform(cal))[0][:, -1])
        cal_p = probabilities(cal_logits, self.temperature)
        scores = 1 - cal_p[np.arange(len(cal_y)), cal_y]
        # Separate thresholds make class-stratified calibration appropriate and
        # avoid letting common/easy classes dominate coverage for rare classes.
        self.set_q = np.asarray([conformal_quantile(scores[cal_y == c], self.config["alpha"])
                                 for c in range(k_classes)])
        self.metadata = dict(metadata or {})
        self.calibration_class_counts = np.bincount(cal_y, minlength=k_classes)
        if 1 / (len(cal) + 1) > self.config["unsupported_alpha"]:
            warnings.warn("Calibration sample is too small to resolve the 1% OOD tail")
        return self

    def predict(self, embeddings, logits):
        z = self._transform(embeddings)
        logits = matrix(logits, "logits", len(self.config["class_names"]))
        if len(z) != len(logits):
            raise ValueError("Embedding/logit row counts differ")
        raw, p = probabilities(logits), probabilities(logits, self.temperature)
        mask = (1 - p) <= self.set_q
        size = mask.sum(axis=1)
        distance, index = self.reference_nn.kneighbors(z)
        report = knn_ood_report(distance, index, self.calibration_distances, self.reference_ids,
                                self.config["warning_alpha"], self.config["unsupported_alpha"])
        entropy = -(p * np.log(np.maximum(p, np.finfo(float).tiny))).sum(axis=1) / np.log(p.shape[1])
        return dict(probabilities=p, raw_probabilities=raw, predicted_class=p.argmax(axis=1),
                    confidence=p.max(axis=1), uncertainty=1 - p.max(axis=1),
                    normalized_entropy=entropy, prediction_set=mask, prediction_set_size=size,
                    review_required=(size != 1) | (report["latent_support"] != "supported"), **report)

    def save(self, path):
        if Path(path).suffix != ".npz":
            raise ValueError("Diagnostics filename must end in .npz")
        np.savez_compressed(path, task="oligomer_classification", config=json.dumps(self.config),
                            metadata=json.dumps(self.metadata), temperature=self.temperature,
                            mean=self.mean, std=self.std, reference=self.reference, set_q=self.set_q,
                            calibration_distances=self.calibration_distances,
                            calibration_class_counts=self.calibration_class_counts,
                            reference_ids=self.reference_ids, validation_ids=self.validation_ids,
                            calibration_ids=self.calibration_ids)

    @classmethod
    def load(cls, path, expected_metadata=None):
        with np.load(path, allow_pickle=False) as f:
            if "task" not in f or str(f["task"]) != "oligomer_classification":
                raise ValueError("Expected a classification diagnostics file")
            obj = cls(**json.loads(str(f["config"])))
            obj.metadata = json.loads(str(f["metadata"]))
            if expected_metadata is not None and obj.metadata != expected_metadata:
                raise ValueError("Classification diagnostics mismatch: checkpoint, preprocessing or label mapping")
            for key in ("temperature", "mean", "std", "reference", "set_q", "calibration_distances",
                        "calibration_class_counts", "reference_ids", "validation_ids", "calibration_ids"):
                setattr(obj, key, f[key].copy())
            obj.temperature = float(obj.temperature)
        obj._build_neighbors()
        return obj


def reliability_bins(prob, labels, n_bins=15):
    prob = matrix(prob, "probabilities")
    y = class_indices(labels, prob.shape[1])
    if len(y) != len(prob) or n_bins < 1 or not np.allclose(prob.sum(1), 1.):
        raise ValueError("Invalid reliability inputs")
    if (prob < 0).any() or (prob > 1).any():
        raise ValueError("Probabilities must lie in [0,1]")
    conf, correct = prob.max(1), prob.argmax(1) == y
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = []
    for i in range(n_bins):
        take = bins == i
        rows.append(dict(bin=i, lower=i / n_bins, upper=(i + 1) / n_bins, n=int(take.sum()),
                         mean_confidence=float(conf[take].mean()) if take.any() else np.nan,
                         accuracy=float(correct[take].mean()) if take.any() else np.nan))
    return rows


def classification_metrics(logits, labels, report, temperature):
    y = class_indices(labels, report["probabilities"].shape[1])
    p = report["probabilities"]
    if len(y) != len(p):
        raise ValueError("Prediction/label counts differ")
    rows = []
    subsets = [("all", np.ones(len(y), dtype=bool))]
    subsets += [(f"class_{i}", y == i) for i in range(p.shape[1])]
    subsets += [(status, report["latent_support"] == status)
                for status in ("supported", "poorly_supported", "unsupported")]
    for name, take in subsets:
        if not take.any():
            continue
        probs, true = p[take], y[take]
        bins = reliability_bins(probs, true)
        ece = sum(b["n"] * abs(b["mean_confidence"] - b["accuracy"]) for b in bins if b["n"]) / len(true)
        raw_bins = reliability_bins(report["raw_probabilities"][take], true)
        raw_ece = sum(b["n"] * abs(b["mean_confidence"] - b["accuracy"]) for b in raw_bins if b["n"]) / len(true)
        onehot = np.eye(p.shape[1])[true]
        sets = report["prediction_set"][take]
        rows.append(dict(subset=name, n=int(take.sum()), accuracy=float((probs.argmax(1) == true).mean()),
                         nll_raw=nll(logits[take], true), nll_calibrated=nll(logits[take], true, temperature),
                         brier_raw=float(np.mean(np.sum((report["raw_probabilities"][take] - onehot)**2, axis=1))),
                         brier_calibrated=float(np.mean(np.sum((probs - onehot)**2, axis=1))),
                         ece_raw=float(raw_ece), ece_calibrated=float(ece),
                         prediction_set_coverage=float(sets[np.arange(len(true)), true].mean()),
                         mean_set_size=float(sets.sum(1).mean()), singleton_fraction=float((sets.sum(1) == 1).mean()),
                         empty_set_fraction=float((sets.sum(1) == 0).mean())))
    return rows


def write_classification_predictions(folder, name, extracted, diagnostics, ids, diagnostics_path):
    report = diagnostics.predict(extracted["embeddings"], extracted["logits"])
    if len(ids) != len(extracted["logits"]):
        raise ValueError("Sample ID count mismatch")
    frame = pd.DataFrame({"sample_id": ids, "predicted_class": report["predicted_class"]})
    frame["predicted_label"] = [CLASS_NAMES[i] for i in report["predicted_class"]]
    for i, label in enumerate(CLASS_NAMES):
        frame[f"probability_{label}"] = report["probabilities"][:, i]
        frame[f"raw_probability_{label}"] = report["raw_probabilities"][:, i]
    for key in ("confidence", "uncertainty", "normalized_entropy", "prediction_set_size",
                "ood_distance", "ood_p", "latent_support", "nearest_reference_id", "review_required"):
        frame[key] = report[key]
    frame["prediction_set"] = [json.dumps([CLASS_NAMES[j] for j in np.flatnonzero(row)])
                                for row in report["prediction_set"]]
    frame["diagnostics_sha256"] = checkpoint_digest(diagnostics_path)
    if "labels" in extracted:
        frame["true_class"] = extracted["labels"]
        frame["correct"] = frame.predicted_class.to_numpy() == extracted["labels"]
        metrics = classification_metrics(extracted["logits"], extracted["labels"], report,
                                         diagnostics.temperature)
        pd.DataFrame(metrics).to_csv(folder / f"{name}_metrics.csv", index=False)
        reliability = []
        for kind, values in (("raw", report["raw_probabilities"]), ("calibrated", report["probabilities"])):
            reliability.extend(dict(version=kind, **row) for row in reliability_bins(values, extracted["labels"]))
        pd.DataFrame(reliability).to_csv(folder / f"{name}_reliability.csv", index=False)
        confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
        np.add.at(confusion, (extracted["labels"], report["predicted_class"]), 1)
        pd.DataFrame(confusion, index=CLASS_NAMES, columns=CLASS_NAMES).rename_axis("true_class").to_csv(
            folder / f"{name}_confusion.csv")
    frame.to_csv(folder / f"{name}_predictions.csv", index=False)
    return frame
