"""Read already processed graph files; supports unlabeled inference graphs.

Expected layout: ROOT/processed/data_<integer>.pt, or data_test_<integer>.pt
when test=True. Files must be trusted local tensor dictionaries or PyG Data objects.
This loader performs no raw-CSV processing and has no graph-generator import.
"""
from pathlib import Path
import re
import pickle
from collections import OrderedDict

import torch
from torch_geometric.data import Dataset, Data

from torch_geometric.data.data import DataTensorAttr, DataEdgeAttr
from torch_geometric.data.storage import GlobalStorage
from deepfisik.data.files import discover_graph_files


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


def load_graph_file(path):
    """Load trusted PyG or tensor graphs with a restricted type list."""
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(list(_PYG_TYPES)):
            graph = torch.load(path, map_location="cpu", weights_only=True)
    else:
        graph = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_GraphPickle)
    if not isinstance(graph, (Data, dict)) or not all(k in graph for k in _FEATURES):
        raise ValueError(f"Expected graph tensors in {path}")
    return graph


def extract_number(name):
    """Compatibility helper: numeric ID from either supported filename form."""
    match = re.fullmatch(r"data_(?:test_)?(\d+)\.pt", Path(name).name)
    return int(match.group(1)) if match else float("inf")


class SMI(Dataset):
    def __init__(self, root, test=False, transform=None, max_samples=None,
                 shuffle=False, seed=42):
        self.test = bool(test)
        self.max_samples = max_samples
        self.shuffle = shuffle
        self.seed = seed
        self._files = []
        super().__init__(str(Path(root).expanduser().resolve()), transform=transform)
        self._files = self._load_file_list()

    def _load_file_list(self):
        return discover_graph_files(self.processed_dir, self.test,
                                     self.max_samples, self.shuffle, self.seed)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return list(self._files)

    def len(self):
        return len(self._files)

    def get(self, idx):
        path = Path(self.processed_dir) / self._files[idx]
        graph = load_graph_file(path)
        return graph if isinstance(graph, Data) else Data(**graph)

    def sample_id(self, idx):
        actual_idx = int(self.indices()[idx])
        return str((Path(self.processed_dir) / self._files[actual_idx]).resolve())

    def file_manifest(self):
        return self.file_manifest_for_rows(self.indices())

    def file_manifest_for_rows(self, rows):
        result = []
        for idx in rows:
            path = Path(self.processed_dir) / self._files[int(idx)]
            stat = path.stat()
            result.append(dict(file_name=path.name, size_bytes=stat.st_size,
                               mtime_ns=stat.st_mtime_ns))
        return result
