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
from deepfisik.diagnostics.common import (matrix, conformal_quantile, assert_disjoint_ids,
                               fit_embedding_scaler, knn_ood_report)

from deepfisik.data.interaction_labels import DIMER_TARGETS, canonical_dimer_metadata
from deepfisik.data.regression_schema import RegressionSpec


def diagnostic_schema(metadata, implicit_spec=RegressionSpec()):
    """Supply the implicit schema of a historical four-head dimer diagnostics file."""
    result = canonical_dimer_metadata(metadata)
    if (result.get("target_order") == list(DIMER_TARGETS) and result.get("checkpoint_sha256")
            and result.get("embedding") == "quantile_pool_before_mlp"
            and "model_variant" not in result and "target_encoding" not in result):
        result.update(model_variant=implicit_spec.variant, target_encoding=implicit_spec.encoding)
    return result


class RegressionDiagnostics:
    """kNN applicability + locally scaled split-conformal prediction intervals.

    'supported' means no latent-distance warning, not validated biology.
    ood_p is a calibrated ID tail rank, NOT P(in distribution | input).
    Intervals have marginal (or optionally joint across all outputs) coverage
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
        self.metadata = canonical_dimer_metadata(metadata or {})
        self.targets = tuple(self.metadata.get("target_order", DIMER_TARGETS))
        ref = matrix(reference_z, "reference embeddings")
        val = matrix(validation_z, "validation embeddings", ref.shape[1])
        cal = matrix(calibration_z, "calibration embeddings", ref.shape[1])
        vy = matrix(validation_y, "validation targets", len(self.targets))
        vp = matrix(validation_pred, "validation predictions", len(self.targets))
        cy = matrix(calibration_y, "calibration targets", len(self.targets))
        cp = matrix(calibration_pred, "calibration predictions", len(self.targets))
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
        if reference_y is None:
            self.training_bounds = np.empty((0, len(self.targets)))
        else:
            ry = matrix(reference_y, "reference targets", len(self.targets))
            if len(ry) != len(ref):
                raise ValueError("Reference target count mismatch")
            self.training_bounds = np.stack((ry.min(axis=0), ry.max(axis=0)))
        return self

    def predict(self, embeddings, predictions):
        z = self._transform(embeddings)
        predictions = matrix(predictions, "predictions", len(self.targets))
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
    def load(cls, path, expected_metadata=None, *, implicit_spec=RegressionSpec()):
        with np.load(path, allow_pickle=False) as f:
            obj = cls(**json.loads(str(f["config"])))
            obj.metadata = diagnostic_schema(json.loads(str(f["metadata"])), implicit_spec)
            obj.targets = tuple(obj.metadata.get('target_order', DIMER_TARGETS))
            if expected_metadata is not None and obj.metadata != diagnostic_schema(expected_metadata, implicit_spec):
                raise ValueError("Diagnostics belong to a different checkpoint or preprocessing configuration")
            for key in ("mean", "std", "reference", "scale_z", "scale_errors", "scale_floor",
                        "interval_q", "calibration_distances", "reference_ids", "validation_ids",
                        "calibration_ids", "training_bounds"):
                setattr(obj, key, f[key].copy())
        obj._build_neighbors()
        return obj


def regression_metrics(truth, predictions, diagnostics, targets=DIMER_TARGETS):
    truth, predictions = matrix(truth, "truth", len(targets)), matrix(predictions, "predictions", len(targets))
    if truth.shape != predictions.shape:
        raise ValueError("Truth/prediction shape mismatch")
    covered = (truth >= diagnostics["lower"]) & (truth <= diagnostics["upper"])
    rows = []
    for label in ("all", "supported", "poorly_supported", "unsupported"):
        take = np.ones(len(truth), dtype=bool) if label == "all" else diagnostics["latent_support"] == label
        if not take.any():
            continue
        for j, name in enumerate(targets):
            error = predictions[take, j] - truth[take, j]
            rows.append(dict(subset=label, parameter=name, n=int(take.sum()),
                             mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                             empirical_coverage=float(covered[take, j].mean()),
                             mean_interval_width=float((diagnostics["upper"]-diagnostics["lower"])[take, j].mean()),
                             all_targets_coverage=float(covered[take].all(axis=1).mean())))
    return rows


def prediction_frame(extracted, diagnostics, sample_ids, training_bounds=None, targets=DIMER_TARGETS):
    import pandas as pd
    pred = extracted["predictions"]
    if len(sample_ids) != len(pred):
        raise ValueError("Sample ID count mismatch")
    frame = pd.DataFrame({"sample_id": list(map(str, sample_ids))})
    for j, name in enumerate(targets):
        frame[f"{name}_prediction"] = pred[:, j]
        frame[f"{name}_lower"] = diagnostics["lower"][:, j]
        frame[f"{name}_upper"] = diagnostics["upper"][:, j]
        if "truth" in extracted:
            frame[f"{name}_true"] = extracted["truth"][:, j]
    for key in ("ood_distance", "ood_p", "latent_support", "nearest_reference_id"):
        frame[key] = diagnostics[key]
    fractions = [i for i, name in enumerate(targets) if name.startswith('AP') or name == 'LF']
    invalid = (pred < 0).any(axis=1) | (pred[:, fractions] > 1).any(axis=1)
    frame["invalid_physical_prediction"] = invalid
    if training_bounds is not None:
        bounds = np.asarray(training_bounds)
        outside = ((pred < bounds[0]) | (pred > bounds[1])).any(axis=1)
        frame["prediction_outside_training_targets"] = outside
    else:
        outside = np.zeros(len(pred), dtype=bool)
    frame["review_required"] = invalid | outside | (frame["latent_support"].values != "supported")
    # A range flag is additional evidence; in-range outputs do not rule out OOD.
    return frame
