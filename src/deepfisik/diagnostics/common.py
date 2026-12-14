"""Numerical helpers shared by regression and classification diagnostics."""
import warnings
import numpy as np


def matrix(x, name, columns=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite 2D array")
    if columns is not None and x.shape[1] != columns:
        raise ValueError(f"{name}: expected {columns} columns, got {x.shape[1]}")
    return x


def conformal_quantile(scores, alpha):
    """Exact finite-sample order statistic; infinity if n is insufficient."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    scores = np.asarray(scores, dtype=float)
    if scores.ndim not in (1, 2) or len(scores) == 0:
        raise ValueError("scores must have at least one row")
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("scores must be finite and nonnegative")
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    if rank > len(scores):
        warnings.warn("Too few calibration examples: using an infinite score threshold")
        return np.full(scores.shape[1:], np.inf)
    return np.sort(scores, axis=0)[rank - 1]


def assert_disjoint_ids(**sets):
    seen = set()
    for name, values in sets.items():
        ids = list(map(str, values))
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError(f"Duplicate or overlapping sample IDs in {name}")
        seen.update(ids)


def fit_embedding_scaler(reference):
    ref = matrix(reference, "reference embeddings")
    raw_std = ref.std(axis=0)
    return ref.mean(axis=0), np.where(raw_std > 1e-8, raw_std, 1.0)


def knn_ood_report(distances, indices, sorted_calibration_scores, reference_ids,
                   warning_alpha=.05, unsupported_alpha=.01):
    """A calibrated ID tail rank, never a posterior OOD probability."""
    score = distances[:, -1]
    n = len(sorted_calibration_scores)
    p = (1 + n - np.searchsorted(sorted_calibration_scores, score, side="left")) / (n + 1)
    status = np.full(len(score), "supported", dtype="<U20")
    status[p <= warning_alpha] = "poorly_supported"
    status[p <= unsupported_alpha] = "unsupported"
    return dict(ood_distance=score, ood_p=p, latent_support=status,
                nearest_reference_id=np.asarray(reference_ids, dtype=str)[indices[:, 0]])
