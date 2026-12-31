"""Read already processed graph files; supports unlabeled inference graphs.

Expected layout: ROOT/processed/data_<integer>.pt, or data_test_<integer>.pt
when test=True. Accepts tensor dictionaries and trusted local PyG Data objects.
This loader performs no raw-CSV processing and checks the expected edge width.
"""
import pickle
from collections import OrderedDict
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.data.data import DataTensorAttr, DataEdgeAttr
from torch_geometric.data.storage import GlobalStorage

from deepfisik.data.files import discover_graph_files
from deepfisik.data.processed import SMI as ProcessedGraphs
from .graphs import EDGE_COLUMNS


_PYG_TYPES = (Data, DataTensorAttr, DataEdgeAttr, GlobalStorage)
_FEATURES = ("x", "edge_index", "edge_attr")


class _GraphPickle:
    """Restricted tensor/PyG reader for the training environment's PyTorch 2.1."""
    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            for cls in (*_PYG_TYPES, OrderedDict, torch._utils._rebuild_tensor_v2):
                if (module, name) == (cls.__module__, cls.__name__):
                    return cls
            raise pickle.UnpicklingError(f"Unsupported graph type {module}.{name}")


def load_tensors(path, *, keep_class=False):
    """Select features in memory, leaving regression targets on disk."""
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(list(_PYG_TYPES)):
            graph = torch.load(path, map_location="cpu", weights_only=True)
    else:
        graph = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_GraphPickle)
    if not isinstance(graph, (Data, dict)) or not all(k in graph for k in _FEATURES):
        raise ValueError(f"Expected classification graph tensors in {path}")
    values = {key: graph[key] for key in _FEATURES}
    if keep_class and "oligoLabel" in graph:
        values["oligoLabel"] = graph["oligoLabel"]
    x, index, attr = (values[k] for k in _FEATURES)
    if (not all(torch.is_tensor(t) and t.ndim == 2 for t in (x, index, attr))
            or x.size(1) != 3 or index.size(0) != 2 or index.dtype != torch.long
            or attr.shape != (index.size(1), len(EDGE_COLUMNS))):
        raise ValueError(f"Invalid classification graph dimensions or index type in {path}")
    return values


class SMI(ProcessedGraphs):
    def get(self, idx):
        path = Path(self.processed_dir) / self._files[idx]
        return Data(**load_tensors(path, keep_class=True))
