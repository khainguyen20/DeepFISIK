"""Read already processed graph files; supports unlabeled inference graphs.

Expected layout: ROOT/processed/data_<integer>.pt, or data_test_<integer>.pt
when test=True. Files must be trusted local torch.save(PyG Data) outputs.
This loader performs no raw-CSV processing and has no graph-generator import.
"""
from pathlib import Path
import re

import torch
from torch_geometric.data import Dataset, Data

from deepfisik.calibrated.common.regressionDatasetFiles import discover_graph_files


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
        # PyG Data is a serialized object, not just a tensor state_dict.
        # Explicit False retains the original loader's semantics on newer
        # PyTorch releases. Load only graph files created by trusted code.
        data = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(data, Data):
            raise TypeError(f"Expected a torch_geometric.data.Data object in {path}")
        # Dataset.__getitem__ applies self.transform exactly once.
        return data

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
