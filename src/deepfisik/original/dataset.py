"""Detection CSV selection, stable movie IDs and optional, versioned graph cache."""
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from deepfisik.original.reader import discover_graph_files, load_tensors
from deepfisik.original.graphs import build_graph


def movie_files(root, limit, *, shuffle=False):
    folder = root / "raw"
    by_id = {}
    for p in folder.iterdir():
        match = re.fullmatch(r"graph_(\d+)\.csv", p.name)
        if not match or not p.is_file():
            continue
        i = int(match[1])
        if i in by_id:
            raise ValueError(f"Duplicate numeric movie ID {i} in {folder}")
        by_id[i] = p
    if not by_id:
        raise FileNotFoundError(f"No graph_<integer>.csv in {folder}")
    files = [by_id[i] for i in sorted(by_id)]
    if limit is not None:
        if limit < 1:
            raise ValueError("Per-class limit must be positive")
        if shuffle:
            np.random.default_rng(42).shuffle(files)
    return files[:limit]


class OligomerDataset(Dataset):
    def __init__(self, sources, config, limit=None, cache_dir=None, processed=False,
                 file_order="numeric"):
        if file_order not in ("numeric", "seed42"):
            raise ValueError(f"Unknown movie order: {file_order}")
        self.file_order = file_order
        # Only previously shuffled manifests need the old selection order.
        shuffle = file_order == "seed42" and limit is not None
        if processed and cache_dir:
            raise ValueError("Choose --processed or --cache-dir")
        self.processed = processed
        self.sources = [
            dict(root=str(Path(s["root"]).expanduser().resolve()), class_index=s.get("class_index"))
            for s in sources
        ]
        self.config = config
        self.records = []
        self.manifest = []
        seen = set()
        for source in self.sources:
            root = Path(source["root"])
            if processed:
                # Pipeline datasets store preprocessing locally. Older exports
                # use a common summary for all class roots.
                metadata = root / "graph_summary" / "preprocessing.json"
                if not metadata.is_file():
                    metadata = root.parent / "graph_summary" / "preprocessing.json"
                if metadata.is_file() and json.loads(metadata.read_text()) != config.graph_metadata():
                    raise ValueError(f"Preprocessing mismatch in {metadata}")
                folder = root / "processed"
                names = discover_graph_files(folder, max_samples=limit, shuffle=shuffle)
                files = [folder / name for name in names]
            else:
                files = movie_files(root, limit, shuffle=shuffle)
            label = source["class_index"]
            if label is not None and label not in range(4):
                raise ValueError("Expected label 0 through 3")
            info = dict(**source, files=[])
            self.manifest.append(info)
            cache = None
            if cache_dir:
                # Cache only features. Class labels always come from the current source.
                key = json.dumps(["tensor_dict_v1", source["root"], config.graph_metadata()], sort_keys=True)
                root = Path(source["root"])
                label_dir = root.parent.name if root.name == "filtered_with_movies" else root.name
                cache = Path(cache_dir).resolve() / (
                    label_dir + "_" + hashlib.sha256(key.encode()).hexdigest()[:24]
                )
            for path in files:
                stat = path.stat()
                identity = stat.st_dev, stat.st_ino
                if identity in seen:
                    raise ValueError(f"Same detection file selected twice: {path}")
                seen.add(identity)
                info["files"].append(
                    dict(file_name=path.name, size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
                )
                target = None
                if cache:
                    target = cache / f"{path.stem}_{stat.st_size}_{stat.st_mtime_ns}.pt"
                self.records.append((path, label, target))

    def __len__(self):
        return len(self.records)

    def sample_id(self, index):
        path = self.records[index][0]
        if self.processed:
            # Keep movie identity consistent for grouping and overlap checks.
            path = path.parent.parent / "raw" / f"graph_{path.stem[5:]}.csv"
        return str(path.resolve())

    def labels(self):
        if any(label is None for _, label, _ in self.records):
            raise ValueError("Training/calibration needs the four class-specific roots")
        return np.array([label for _, label, _ in self.records], dtype=np.int64)

    def __getitem__(self, index):
        path, label, cache = self.records[index]
        if self.processed:
            tensors = load_tensors(path)
        elif cache and cache.is_file():
            tensors = load_tensors(cache)
        else:
            arrays = build_graph(path, self.config)
            tensors = {
                name: torch.from_numpy(a) for name, a in zip(("x", "edge_index", "edge_attr"), arrays)
            }
            if cache:
                # Other workers/readers see only complete cache entries.
                cache.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as temp:
                    tmp = Path(temp.name)
                try:
                    torch.save(tensors, tmp)
                    tmp.replace(cache)
                finally:
                    tmp.unlink(missing_ok=True)
        graph = Data(**tensors)
        if self.config.normalize_xy:
            # Transform each graph before batching, after any cache write.
            xy = graph.x[:, :2]
            low, high = torch.aminmax(xy, dim=0)
            span = high - low
            graph.x = graph.x.clone()
            graph.x[:, :2] = (xy - low) / torch.where(span > 0, span, torch.ones_like(span))
        if label is not None:
            graph.oligoLabel = torch.tensor([label], dtype=torch.long)
        return graph


def verify_movies(dataset, saved, legacy=False):
    """Allow *only* the graph filename convention to change for legacy splits."""
    if not legacy:
        if saved != dataset.manifest:
            raise ValueError("Detection files or order changed since splitting")
        return
    if not saved or len(saved) != len(dataset.manifest):
        raise ValueError("Missing original ordered file lists")
    for source, old in zip(dataset.manifest, saved):
        if any(source[k] != old[k] for k in ("root", "class_index")):
            raise ValueError("Legacy class roots changed")
        expected = [f["file_name"] if dataset.processed else "data_" + Path(f["file_name"]).stem[6:] + ".pt" for f in source["files"]]
        if expected != [f["file_name"] for f in old["files"]]:
            raise ValueError("Movie IDs/order differ from the legacy run. Check roots and --limit.")
