"""Calibrated applicability and regression intervals; NumPy/scikit-learn only.

Fit after freezing the regressor. Training embeddings define OOD distances;
validation residuals define a local error scale; independent calibration data
set the interval quantiles and the OOD tail ranks. Never fit on final test data.
"""
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from deepfisik.calibrated.common.sharedDiagnostics import (matrix, conformal_quantile, assert_disjoint_ids,
                               fit_embedding_scaler, knn_ood_report)

from deepfisik.data.interaction_labels import DIMER_TARGETS as TARGETS, canonical_dimer_metadata
N_TARGETS = len(TARGETS)






def validate_splits(splits, n, groups=None):
    """All four splits must be nonempty, disjoint, and cover this dataset."""
    names = ("train", "validation", "calibration", "test")
    if set(splits) != set(names):
        raise ValueError(f"splits must contain exactly {names}")
    seen, group_seen = set(), set()
    for name in names:
        idx = splits[name]
        if not idx or any(not isinstance(i, (int, np.integer)) for i in idx):
            raise ValueError(f"{name} must contain integer dataset indices")
        if len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= n:
            raise ValueError(f"Invalid/duplicate indices in {name}")
        if seen.intersection(idx):
            raise ValueError("Split leakage: overlapping dataset indices")
        seen.update(idx)
        if groups is not None:
            g = {str(groups[i]) for i in idx}
            if group_seen.intersection(g):
                raise ValueError("Split leakage: a simulation/movie occurs in multiple splits")
            group_seen.update(g)
    if seen != set(range(n)):
        raise ValueError("Splits must cover every dataset row exactly once")


def split_counts(n, fractions):
    """Return whole-group counts in train, validation, calibration, test order."""
    values = np.asarray(fractions, dtype=float)
    if (values.shape != (4,) or not np.isfinite(values).all()
            or (values <= 0).any() or not np.isclose(values.sum(), 1., atol=1e-8, rtol=0)):
        raise ValueError("Supply four positive split fractions that sum to one.")
    counts = [int(n * value) for value in values]
    counts[0] += n - sum(counts)
    if min(counts) < 1:
        raise ValueError(f"{n} independent groups cannot fill every split with the chosen fractions.")
    return counts


def make_splits(n, seed=50, groups=None, fractions=(.60, .15, .15, .10)):
    """Split whole groups. The four-target workflow retains its original defaults."""
    if groups is None:
        groups = [str(i) for i in range(n)]
    if len(groups) != n:
        raise ValueError("One group ID is required per dataset row")
    groups = np.asarray(groups, dtype=str)
    unique = np.unique(groups)
    shuffled = np.random.default_rng(seed).permutation(unique)
    counts = split_counts(len(unique), fractions)
    splits, start = {}, 0
    for name, count in zip(("train", "validation", "calibration", "test"), counts):
        selected = shuffled[start:start + count]
        splits[name] = np.flatnonzero(np.isin(groups, selected)).tolist()
        start += count
    validate_splits(splits, n, groups)
    return splits




class RegressionDiagnostics:
    """kNN applicability + locally scaled split-conformal prediction intervals.

    'supported' means no latent-distance warning, not validated biology.
    ood_p is a calibrated ID tail rank, NOT P(in distribution | input).
    Intervals have marginal (or optionally joint across four outputs) coverage
    for exchangeable calibration/future examples. No conditional/OOD guarantee.
    """
    def __init__(self, k=10, local_k=30, alpha=.10, coverage="marginal",
                 warning_alpha=.05, unsupported_alpha=.01):
        if k < 1 or local_k < 1 or int(k) != k or int(local_k) != local_k:
            raise ValueError("Neighbor counts must be positive integers")
        if not 0 < alpha < 1 or coverage not in ("marginal", "joint"):
            raise ValueError("Invalid interval settings")
        if not 0 < unsupported_alpha < warning_alpha < 1:
            raise ValueError("Require 0 < unsupported_alpha < warning_alpha < 1")
        self.config = dict(k=int(k), local_k=int(local_k), alpha=float(alpha),
                           coverage=coverage, warning_alpha=float(warning_alpha),
                           unsupported_alpha=float(unsupported_alpha))

    def _transform(self, z):
        return (matrix(z, "embeddings", len(self.mean)) - self.mean) / self.std

    def _build_neighbors(self):
        self.reference_nn = NearestNeighbors(n_neighbors=self.config["k"]).fit(self.reference)
        self.scale_nn = NearestNeighbors(n_neighbors=self.config["local_k"]).fit(self.scale_z)

    def _local_scale(self, z):
        idx = self.scale_nn.kneighbors(z, return_distance=False)
        return np.maximum(self.scale_errors[idx].mean(axis=1), self.scale_floor)

    def fit(self, reference_z, validation_z, validation_y, validation_pred,
            calibration_z, calibration_y, calibration_pred, *, reference_ids,
            validation_ids, calibration_ids, reference_y=None, metadata=None):
        ref = matrix(reference_z, "reference embeddings")
        val = matrix(validation_z, "validation embeddings", ref.shape[1])
        cal = matrix(calibration_z, "calibration embeddings", ref.shape[1])
        vy = matrix(validation_y, "validation targets", N_TARGETS)
        vp = matrix(validation_pred, "validation predictions", N_TARGETS)
        cy = matrix(calibration_y, "calibration targets", N_TARGETS)
        cp = matrix(calibration_pred, "calibration predictions", N_TARGETS)
        if not len(val) == len(vy) == len(vp) == len(validation_ids):
            raise ValueError("Validation row counts differ")
        if not len(cal) == len(cy) == len(cp) == len(calibration_ids):
            raise ValueError("Calibration row counts differ")
        if len(ref) != len(reference_ids):
            raise ValueError("Reference row counts differ")
        assert_disjoint_ids(reference=reference_ids, validation=validation_ids,
                            calibration=calibration_ids)
        if self.config["k"] > len(ref) or self.config["local_k"] > len(val):
            raise ValueError("Neighbor counts exceed reference/validation size")
        if 1 / (len(cal) + 1) > self.config["unsupported_alpha"]:
            warnings.warn("Calibration set is too small to resolve the unsupported tail threshold")
        self.mean, self.std = fit_embedding_scaler(ref)
        self.reference, self.scale_z = self._transform(ref), self._transform(val)
        self.scale_errors = np.abs(vy - vp)
        self.scale_floor = np.maximum(.1 * np.median(self.scale_errors, axis=0), 1e-8)
        self._build_neighbors()
        cal_z = self._transform(cal)
        self.calibration_distances = np.sort(self.reference_nn.kneighbors(cal_z)[0][:, -1])
        scores = np.abs(cy - cp) / self._local_scale(cal_z)
        if self.config["coverage"] == "joint":
            scores = scores.max(axis=1)
        self.interval_q = conformal_quantile(scores, self.config["alpha"])
        self.reference_ids = np.asarray(reference_ids, dtype=str)
        self.validation_ids = np.asarray(validation_ids, dtype=str)
        self.calibration_ids = np.asarray(calibration_ids, dtype=str)
        self.metadata = dict(metadata or {})
        if reference_y is None:
            self.training_bounds = np.empty((0, N_TARGETS))
        else:
            ry = matrix(reference_y, "reference targets", N_TARGETS)
            if len(ry) != len(ref):
                raise ValueError("Reference target count mismatch")
            self.training_bounds = np.stack((ry.min(axis=0), ry.max(axis=0)))
        return self

    def predict(self, embeddings, predictions):
        z = self._transform(embeddings)
        predictions = matrix(predictions, "predictions", N_TARGETS)
        if len(z) != len(predictions):
            raise ValueError("Embedding/prediction row counts differ")
        distances, idx = self.reference_nn.kneighbors(z)
        report = knn_ood_report(distances, idx, self.calibration_distances,
                                self.reference_ids, self.config["warning_alpha"],
                                self.config["unsupported_alpha"])
        radius = self._local_scale(z) * self.interval_q
        return dict(lower=predictions - radius, upper=predictions + radius, **report)

    def save(self, path):
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError("Diagnostics filename must end in .npz")
        np.savez_compressed(path, config=json.dumps(self.config), metadata=json.dumps(self.metadata),
                            mean=self.mean, std=self.std, reference=self.reference,
                            scale_z=self.scale_z, scale_errors=self.scale_errors,
                            scale_floor=self.scale_floor, interval_q=self.interval_q,
                            calibration_distances=self.calibration_distances,
                            training_bounds=self.training_bounds,
                            reference_ids=self.reference_ids, validation_ids=self.validation_ids,
                            calibration_ids=self.calibration_ids)

    @classmethod
    def load(cls, path, expected_metadata=None):
        with np.load(path, allow_pickle=False) as f:
            obj = cls(**json.loads(str(f["config"])))
            obj.metadata = canonical_dimer_metadata(json.loads(str(f["metadata"])))
            if expected_metadata is not None and obj.metadata != canonical_dimer_metadata(expected_metadata):
                raise ValueError("Diagnostics belong to a different checkpoint or preprocessing configuration")
            for key in ("mean", "std", "reference", "scale_z", "scale_errors", "scale_floor",
                        "interval_q", "calibration_distances", "reference_ids", "validation_ids",
                        "calibration_ids", "training_bounds"):
                setattr(obj, key, f[key].copy())
        obj._build_neighbors()
        return obj


def regression_metrics(truth, predictions, diagnostics):
    truth, predictions = matrix(truth, "truth", N_TARGETS), matrix(predictions, "predictions", N_TARGETS)
    if truth.shape != predictions.shape:
        raise ValueError("Truth/prediction shape mismatch")
    covered = (truth >= diagnostics["lower"]) & (truth <= diagnostics["upper"])
    rows = []
    for label in ("all", "supported", "poorly_supported", "unsupported"):
        take = np.ones(len(truth), dtype=bool) if label == "all" else diagnostics["latent_support"] == label
        if not take.any():
            continue
        for j, name in enumerate(TARGETS):
            error = predictions[take, j] - truth[take, j]
            rows.append(dict(subset=label, parameter=name, n=int(take.sum()),
                             mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                             empirical_coverage=float(covered[take, j].mean()),
                             mean_interval_width=float((diagnostics["upper"]-diagnostics["lower"])[take, j].mean()),
                             all_targets_coverage=float(covered[take].all(axis=1).mean())))
    return rows
