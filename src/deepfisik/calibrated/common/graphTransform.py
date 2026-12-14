"""Graph features used by the calibrated classifier and dimer regressors."""
import torch

from deepfisik.data.interaction_labels import DIMER_ALIASES, dimer_target_value


class FeatureTransform:
    """Clone the graph, select the first three node columns and normalize x/y."""

    def __call__(self, original):
        data = original.clone()
        if data.x is None or data.x.ndim != 2 or data.x.shape[1] < 3 or data.x.shape[0] < 2:
            raise ValueError("Each graph needs at least two nodes and x[:, :3]")
        if data.edge_attr is None or data.edge_attr.ndim != 2:
            raise ValueError("Each graph needs a 2D edge_attr array")
        x, edge = data.x[:, :3].float().clone(), data.edge_attr.float().clone()
        if not torch.isfinite(x).all() or not torch.isfinite(edge).all():
            raise ValueError("Nonfinite node or edge features")
        span = x[:, :2].max(dim=0).values - x[:, :2].min(dim=0).values
        if (span <= 0).any():
            raise ValueError("Cannot min-max normalize a graph with zero x or y extent")
        x[:, :2] = (x[:, :2] - x[:, :2].min(dim=0).values) / span
        data.x = x
        data.edge_attr = edge
        return data

    def config(self):
        return dict(version="original_newTransform3_clone_v1", node_slice=[0, 3])


def normalize_dimer_targets(data, names):
    """Convert labels on a cloned dimer graph to one schema before PyG batches it."""
    for name in names:
        value = dimer_target_value(data, name)
        if value is not None:
            setattr(data, name, torch.as_tensor(value, dtype=torch.float32).reshape(-1).clone())
    for aliases in DIMER_ALIASES.values():
        for alias in aliases:
            if getattr(data, alias, None) is not None:
                delattr(data, alias)
    return data
