"""Shared preprocessing, physical units, inference and integrated gradients."""
import warnings

import numpy as np
import torch

from torch_geometric.data import Data

from deepfisik.data.regression_schema import RegressionSpec, convert_column
from deepfisik.data.transforms import FeatureTransform
from deepfisik.data.provenance import checkpoint_digest


class GraphTransform(FeatureTransform):
    """Keep features and selected scalar targets, with a consistent schema for PyG."""
    def __init__(self, spec=RegressionSpec(), include_labels=True):
        self.spec = spec
        self.include_labels = include_labels

    def __call__(self, original):
        if self.include_labels:
            label = getattr(original, "oligoLabel", None)
            size = {"dimer": 2, "trimer": 3, "tetramer": 4}[self.spec.state]
            if ((label is not None and (torch.as_tensor(label) != size - 1).any())
                    or any(getattr(original, f"{prefix}{i}", None) is not None
                           for prefix in ("AP", "DR") for i in range(size + 1, 5))):
                raise ValueError(f"Graph labels do not match --state {self.spec.state}")
            if size == 2:
                for prefix in ("AP", "DR"):
                    if all(getattr(original, prefix + n, None) is not None for n in ("1", "2")):
                        raise ValueError(f"Ambiguous dimer labels {prefix}1 and {prefix}2")
        data = super().__call__(original)
        graph = Data(x=data.x, edge_attr=data.edge_attr, edge_index=data.edge_index)
        if self.include_labels:
            for name in self.spec.targets:
                value = self.spec.label(data, name)
                if value is not None:
                    value = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
                    if value.numel() != 1:
                        raise ValueError(f"Expected one {name} value per graph")
                    setattr(graph, name, value.clone())
        return graph


def physical_targets(data, device, spec=RegressionSpec()):
    values = [spec.label(data, name) for name in spec.targets]
    missing = [name for name, value in zip(spec.targets, values) if value is None]
    if missing:
        raise ValueError(f"Labeled {spec.state} simulations required here; missing {missing}")
    columns = [torch.as_tensor(v, dtype=torch.float32, device=device).reshape(-1) for v in values]
    y = torch.stack(columns, dim=1)
    fractions = [i for i, name in enumerate(spec.targets) if name.startswith("AP") or name == "LF"]
    if not torch.isfinite(y).all() or (y < 0).any() or (y[:, fractions] > 1).any():
        raise ValueError("Physical targets must be finite and nonnegative; AP and LF must lie in [0, 1]")
    return y


def _convert(values, time_step, spec, decode):
    if values.ndim != 2 or values.shape[1] != len(spec.targets):
        raise ValueError(f"Expected columns {spec.targets}")
    return torch.stack([convert_column(values[:, i], name, time_step, decode, lf_scale=spec.lf_scale)
                        for i, name in enumerate(spec.targets)], dim=1)


def encode_targets(y, time_step, spec=RegressionSpec()):
    return _convert(y, time_step, spec, False)


def decode_predictions(raw, time_step, spec=RegressionSpec()):
    return _convert(raw, time_step, spec, True)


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
                raw_rows.append(torch.cat(outputs[3:3 + len(model.spec.targets)], dim=1).cpu())
                z_rows.append(outputs[3 + len(model.spec.targets)].cpu())
                if require_labels:
                    truth.append(physical_targets(data, device, model.spec).cpu())
    finally:
        model.train(was_training)
    if not raw_rows:
        raise ValueError("Empty loader")
    raw = torch.cat(raw_rows)
    result = dict(raw=raw.numpy(), predictions=decode_predictions(raw, time_step, model.spec).numpy(),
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


def diagnostic_metadata(checkpoint_path, time_step, transform):
    spec = transform.spec
    metadata = dict(checkpoint_sha256=checkpoint_digest(checkpoint_path),
                    time_step=float(time_step), transform=transform.config(),
                    target_order=list(spec.targets), embedding="quantile_pool_before_mlp",
                    sample_id_scheme="loader_paths_or_root_row_v2")
    metadata.update(model_variant=spec.variant, target_encoding=spec.encoding)
    return metadata


def integrated_gradients(model, graph, device, time_step, node_baseline,
                         edge_baseline, steps=64):
    """One graph, all outputs in target units, fixed graph connectivity.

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
    gx = [torch.zeros_like(x) for _ in model.spec.targets]
    ge = [torch.zeros_like(edge) for _ in model.spec.targets]
    was_training = model.training
    model.eval()
    try:
        for i in range(steps + 1):
            t = i / steps
            xx = (bx + t * dx).detach().requires_grad_(True)
            ee = (be + t * de).detach().requires_grad_(True)
            out = model(xx, data.edge_index.long(), ee, data.batch, device)
            pred = decode_predictions(torch.cat(out[3:3 + len(model.spec.targets)], dim=1), time_step, model.spec)
            weight = .5 if i in (0, steps) else 1.
            for j in range(len(model.spec.targets)):
                a, b = torch.autograd.grad(pred[0, j], (xx, ee),
                                           retain_graph=j < len(model.spec.targets) - 1, allow_unused=True)
                if a is not None:
                    gx[j] += weight * a.detach()
                if b is not None:
                    ge[j] += weight * b.detach()
        with torch.no_grad():
            actual = model(x, data.edge_index.long(), edge, data.batch, device)
            baseline = model(bx, data.edge_index.long(), be, data.batch, device)
            actual_y = decode_predictions(torch.cat(actual[3:3 + len(model.spec.targets)], dim=1), time_step, model.spec)[0]
            baseline_y = decode_predictions(torch.cat(baseline[3:3 + len(model.spec.targets)], dim=1), time_step, model.spec)[0]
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
