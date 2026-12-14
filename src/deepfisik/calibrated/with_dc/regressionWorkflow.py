"""Shared preprocessing, physical units, inference and integrated gradients."""
import hashlib
import json
import warnings

import numpy as np
import torch

from deepfisik.calibrated.with_dc.regressionTargets import (
    DC_SCALE, MODEL_VARIANT, N_TARGETS, TARGET_ENCODING, TARGETS, validate_checkpoint_schema,
)
from deepfisik.calibrated.common.graphTransform import FeatureTransform, normalize_dimer_targets
from deepfisik.data.interaction_labels import dimer_target_value


class GraphTransform(FeatureTransform):
    """Normalize graph features and dimer labels on a copy for batching."""

    def __call__(self, original):
        return normalize_dimer_targets(super().__call__(original), TARGETS)


def physical_targets(data, device):
    # Also accept aliases when an external caller bypasses GraphTransform.
    values = [dimer_target_value(data, key) for key in TARGETS]
    missing = [key for key, value in zip(TARGETS, values) if value is None]
    if missing:
        raise ValueError(f"Labeled simulations required here; missing {missing}. "
                         "Expected dimer fields AP2 and DR2 (legacy AP/DR or AP1/DR1 are also accepted).")
    y = torch.stack([
        torch.as_tensor(value, dtype=torch.float32, device=device).reshape(-1)
        for value in values
    ], dim=1)
    if not torch.isfinite(y).all() or (y[:, [1, 2, 4]] < 0).any():
        raise ValueError("Targets must be finite; DR2, RD and DC must be nonnegative")
    if ((y[:, [0, 3]] < 0) | (y[:, [0, 3]] > 1)).any():
        raise ValueError("AP2 and LF must lie in [0, 1]")
    return y


def encode_targets(y, time_step):
    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("time_step must be finite and positive")
    if y.ndim != 2 or y.shape[1] != N_TARGETS:
        raise ValueError(f"Expected target columns {TARGETS}")
    if (y[:, 4] < 0).any():
        raise ValueError("DC must be nonnegative before square-root encoding")
    return torch.stack((y[:, 0] * 50, y[:, 1] * 20 * time_step,
                        y[:, 2], y[:, 3] * 10,
                        DC_SCALE * torch.sqrt(2 * y[:, 4] * time_step)), dim=1)


def decode_predictions(raw, time_step):
    """Decode all five outputs to their original label units.

    The DC head is nonnegative and represents 30*sqrt(2*D*time_step).
    Conformal intervals are subsequently calibrated directly in physical units;
    their endpoints are never passed through this nonlinear conversion.
    """
    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("time_step must be finite and positive")
    if raw.ndim != 2 or raw.shape[1] != N_TARGETS:
        raise ValueError(f"Expected prediction columns {TARGETS}")
    return torch.stack((raw[:, 0] / 50, raw[:, 1] / (20 * time_step),
                        raw[:, 2], raw[:, 3] / 10,
                        (raw[:, 4] / DC_SCALE).square() / (2 * time_step)), dim=1)


def run_model(model, data, device, embeddings=False):
    return model(data.x.to(device), data.edge_index.long().to(device),
                 data.edge_attr.to(device), data.batch.to(device), device,
                 return_embeddings=embeddings)


def extract_predictions(model, loader, device, time_step, require_labels=True):
    was_training = model.training
    model.eval()
    raw_rows, z_rows, truth = [], [], []
    try:
        with torch.no_grad():
            for data in loader:
                outputs = run_model(model, data, device, embeddings=True)
                raw_rows.append(torch.cat(outputs[3:3 + N_TARGETS], dim=1).cpu())
                z_rows.append(outputs[3 + N_TARGETS].cpu())
                if require_labels:
                    truth.append(physical_targets(data, device).cpu())
    finally:
        model.train(was_training)
    if not raw_rows:
        raise ValueError("Empty loader")
    raw = torch.cat(raw_rows)
    result = dict(raw=raw.numpy(), predictions=decode_predictions(raw, time_step).numpy(),
                  embeddings=torch.cat(z_rows).numpy())
    if require_labels:
        result["truth"] = torch.cat(truth).numpy()
    if any(not np.isfinite(v).all() for v in result.values()):
        raise ValueError("Model produced nonfinite predictions or embeddings")
    return result


def feature_means(loader):
    """Training-only baselines; feature means weight each node/edge equally."""
    node_sum = edge_sum = None
    n_nodes = n_edges = 0
    for data in loader:
        ns, es = data.x.double().sum(0), data.edge_attr.double().sum(0)
        node_sum = ns if node_sum is None else node_sum + ns
        edge_sum = es if edge_sum is None else edge_sum + es
        n_nodes += data.x.shape[0]
        n_edges += data.edge_attr.shape[0]
    if not n_nodes or not n_edges:
        raise ValueError("Training data must include nodes and edges")
    return (node_sum / n_nodes).float().tolist(), (edge_sum / n_edges).float().tolist()


def checkpoint_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def diagnostic_metadata(checkpoint_path, time_step, transform):
    return dict(checkpoint_sha256=checkpoint_digest(checkpoint_path),
                time_step=float(time_step), transform=transform.config(),
                target_order=list(TARGETS), model_variant=MODEL_VARIANT,
                target_encoding=TARGET_ENCODING, embedding="quantile_pool_before_mlp",
                sample_id_scheme="loader_paths_or_root_row_v2")


def prediction_frame(extracted, diagnostics, sample_ids, training_bounds=None):
    import pandas as pd
    pred = extracted["predictions"]
    if len(sample_ids) != len(pred):
        raise ValueError("Sample ID count mismatch")
    frame = pd.DataFrame({"sample_id": list(map(str, sample_ids))})
    for j, name in enumerate(TARGETS):
        frame[f"{name}_prediction"] = pred[:, j]
        frame[f"{name}_lower"] = diagnostics["lower"][:, j]
        frame[f"{name}_upper"] = diagnostics["upper"][:, j]
        if "truth" in extracted:
            frame[f"{name}_true"] = extracted["truth"][:, j]
    for key in ("ood_distance", "ood_p", "latent_support", "nearest_reference_id"):
        frame[key] = diagnostics[key]
    invalid = ((pred[:, [1, 2, 4]] < 0).any(axis=1)
               | ((pred[:, [0, 3]] < 0) | (pred[:, [0, 3]] > 1)).any(axis=1))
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


def integrated_gradients(model, graph, device, time_step, node_baseline,
                         edge_baseline, steps=64):
    """One graph, all five outputs in target units, fixed graph connectivity.

    Uses trapezoidal integration and autograd.grad, so parameter .grad fields
    are not filled. No attention-weight-as-explanation claim is made.
    Baseline interpolation need not correspond to physically realizable graphs.
    """
    if steps < 2:
        raise ValueError("Use at least two integration steps")
    from torch_geometric.data import Batch
    data = Batch.from_data_list([graph]).to(device)
    x, edge = data.x.detach(), data.edge_attr.detach()
    bx = torch.as_tensor(node_baseline, device=device, dtype=x.dtype).expand_as(x)
    be = torch.as_tensor(edge_baseline, device=device, dtype=edge.dtype).expand_as(edge)
    dx, de = x - bx, edge - be
    gx = [torch.zeros_like(x) for _ in TARGETS]
    ge = [torch.zeros_like(edge) for _ in TARGETS]
    was_training = model.training
    model.eval()
    try:
        for i in range(steps + 1):
            t = i / steps
            xx = (bx + t * dx).detach().requires_grad_(True)
            ee = (be + t * de).detach().requires_grad_(True)
            out = model(xx, data.edge_index.long(), ee, data.batch, device)
            pred = decode_predictions(torch.cat(out[3:3 + N_TARGETS], dim=1), time_step)
            weight = .5 if i in (0, steps) else 1.
            for j in range(len(TARGETS)):
                a, b = torch.autograd.grad(pred[0, j], (xx, ee),
                                           retain_graph=j < len(TARGETS) - 1, allow_unused=True)
                if a is not None:
                    gx[j] += weight * a.detach()
                if b is not None:
                    ge[j] += weight * b.detach()
        with torch.no_grad():
            actual = model(x, data.edge_index.long(), edge, data.batch, device)
            baseline = model(bx, data.edge_index.long(), be, data.batch, device)
            actual_y = decode_predictions(torch.cat(actual[3:3 + N_TARGETS], dim=1), time_step)[0]
            baseline_y = decode_predictions(torch.cat(baseline[3:3 + N_TARGETS], dim=1), time_step)[0]
        node_attr = torch.stack([dx * g / steps for g in gx])
        edge_attr = torch.stack([de * g / steps for g in ge])
        delta = actual_y - baseline_y
        residual = delta - node_attr.sum((1, 2)) - edge_attr.sum((1, 2))
        if (residual.abs() > 1e-3 + .01 * delta.abs()).any():
            warnings.warn("IG completeness residual is large; increase --steps and compare baselines")
        return dict(node_attributions=node_attr.cpu().numpy(),
                    edge_attributions=edge_attr.cpu().numpy(),
                    prediction=actual_y.cpu().numpy(), baseline_prediction=baseline_y.cpu().numpy(),
                    completeness_residual=residual.cpu().numpy(),
                    edge_index=data.edge_index.cpu().numpy(), node_features=x.cpu().numpy(),
                    edge_features=edge.cpu().numpy())
    finally:
        model.train(was_training)
