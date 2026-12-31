"""Read already processed graph files; supports unlabeled inference graphs.

Expected layout: ROOT/processed/data_<integer>.pt, or data_test_<integer>.pt
when test=True. Accepts tensor dictionaries and trusted local PyG Data objects.
This loader performs no raw-CSV processing and checks the expected edge width.
"""
from pathlib import Path

import torch
from torch_geometric.data import Data

from deepfisik.data.processed import SMI as ProcessedGraphs, load_graph_file, _FEATURES
from .graphs import EDGE_COLUMNS


def load_tensors(path):
    """Select classifier features without propagating regression labels."""
    graph = load_graph_file(path)
    values = {key: graph[key] for key in _FEATURES}
    x, index, attr = (values[k] for k in _FEATURES)
    if (not all(torch.is_tensor(t) and t.ndim == 2 for t in (x, index, attr))
            or x.size(1) != 3 or index.size(0) != 2 or index.dtype != torch.long
            or attr.shape != (index.size(1), len(EDGE_COLUMNS))):
        raise ValueError(f"Invalid classification graph dimensions or index type in {path}")
    if (x.size(0) < 2 or not torch.isfinite(x).all() or not torch.isfinite(attr).all()
            or (index.numel() and (int(index.min()) < 0 or int(index.max()) >= len(x)))):
        raise ValueError(f"Invalid classification nodes, edge values or indices in {path}")
    return values


class SMI(ProcessedGraphs):
    def get(self, idx):
        path = Path(self.processed_dir) / self._files[idx]
        return Data(**load_tensors(path))
