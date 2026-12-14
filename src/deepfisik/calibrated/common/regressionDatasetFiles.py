"""File selection and identity checks for existing processed PyG graphs.

This module has no PyTorch dependency so discovery/split checks can be tested
independently of GPU software. It never constructs or modifies a graph.
"""
import importlib
from pathlib import Path
import re

import numpy as np


def graph_reader_class(module_name, class_name):
    if module_name == "datasetInteractionsReadAll":
        module_name = "deepfisik.calibrated.common.datasetInteractionsReadAll"
    return getattr(importlib.import_module(module_name), class_name)


def discover_graph_files(processed_dir, test=False, max_samples=None,
                         shuffle=False, seed=42):
    folder = Path(processed_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Expected processed graph directory: {folder}")
    if max_samples is not None and (not isinstance(max_samples, (int, np.integer))
                                    or max_samples < 1):
        raise ValueError("max_samples must be a positive integer or None")
    prefix = "data_test_" if test else "data_"
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.pt")
    matched = []
    for path in folder.iterdir():
        match = pattern.fullmatch(path.name)
        if match and path.is_file():
            matched.append((int(match.group(1)), path.name))
    matched.sort()
    if not matched:
        raise FileNotFoundError(f"No {prefix}<integer>.pt graph files in {folder}")
    numbers = [item[0] for item in matched]
    if len(numbers) != len(set(numbers)):
        raise ValueError("Duplicate numeric graph IDs (e.g. data_1.pt and data_01.pt)")
    files = [item[1] for item in matched]
    if shuffle:
        np.random.default_rng(seed).shuffle(files)
    if max_samples is not None:
        files = files[:max_samples]
    return files


def dataset_sample_ids(dataset, data_root, indices):
    """Use actual processed file paths when available, including PyG subsets."""
    if callable(getattr(dataset, "sample_id", None)):
        return [str(dataset.sample_id(i)) for i in indices]
    root = str(Path(data_root).resolve())
    return [f"{root}::row_{i}" for i in indices]


def dataset_file_manifest(dataset):
    """Return ordered filename/size/mtime records if the loader supports them.

    These detect common replacements/reordering, not byte-identical duplicates
    under different names or edits that preserve size and modification time.
    """
    if callable(getattr(dataset, "file_manifest", None)):
        return dataset.file_manifest()
    return None


def saved_source_rows(datasets, manifest):
    """Replay each source's recorded filenames, even if more graphs were added.

    Custom readers without a filename inventory use their saved source indices.
    Manifests from older uncapped readers can have neither field.
    """
    inventories = manifest.get("dataset_files") or []
    if len(inventories) != len(datasets):
        return manifest.get("selected_rows")
    rows = []
    offset = 0
    for source, dataset in zip(inventories, datasets):
        files = source.get("files")
        names = getattr(dataset, "processed_file_names", None)
        if files is None or names is None:
            return manifest.get("selected_rows")
        index = {name: offset + i for i, name in enumerate(names)}
        try:
            rows.extend(index[record["file_name"]] for record in files)
        except KeyError as exc:
            raise ValueError(f"Graph missing from the saved split: {exc}") from exc
        offset += len(dataset)
    return rows


def check_file_manifest(dataset, split_manifest):
    saved = split_manifest.get("dataset_files")
    if saved is not None and saved != dataset_file_manifest(dataset):
        raise ValueError("Processed graph files/order changed since the split manifest was saved")
