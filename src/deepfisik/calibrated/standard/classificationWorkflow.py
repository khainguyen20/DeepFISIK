"""Graph adapters, targets, inference and reports for oligomer classification."""
from bisect import bisect_right
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from deepfisik.calibrated.standard.classificationDiagnostics import CLASS_NAMES, class_indices, classification_metrics, reliability_bins
from deepfisik.calibrated.common.graphTransform import FeatureTransform
from deepfisik.calibrated.standard.regressionWorkflow import checkpoint_digest
from deepfisik.calibrated.common.regressionDatasetFiles import (
    dataset_file_manifest, dataset_sample_ids, graph_reader_class, saved_source_rows,
)


class ClassificationTransform:
    """Same first-three-node/min-max transform as the original four adapters.

    Builds a consistent Data schema across classes, dropping unused regression
    labels/metadata so PyG can batch monomer/dimer/trimer/tetramer graphs.
    fixed_class is set from a known class-specific simulation folder only.
    Unknown experimental inputs use fixed_class=None, with no synthetic label.
    """
    def __init__(self, fixed_class=None):
        self.fixed_class = fixed_class
        if fixed_class is not None and fixed_class not in range(len(CLASS_NAMES)):
            raise ValueError("fixed_class must be 0, 1, 2 or 3")

    def config(self):
        return dict(features=FeatureTransform().config(),
                    schema="x_edge_index_edge_attr_optional_integer_oligoLabel_v1")

    def __call__(self, original):
        graph = FeatureTransform()(original)
        clean = Data(x=graph.x, edge_index=graph.edge_index.long(), edge_attr=graph.edge_attr)
        label = self.fixed_class
        if label is None and getattr(original, "oligoLabel", None) is not None:
            values = torch.as_tensor(original.oligoLabel).detach().cpu().numpy()
            if values.ndim == 1 and values.size == len(CLASS_NAMES):
                values = values.reshape(1, -1)
            labels = class_indices(values, len(CLASS_NAMES))
            if len(labels) != 1:
                raise ValueError("Each graph needs a single oligomer class")
            label = int(labels[0])
        if label is not None:
            clean.oligoLabel = torch.tensor([label], dtype=torch.long)
        return clean


class OligomerDataset(Dataset):
    """Combine known class roots or one mixed/unlabeled root in a stable order."""
    def __init__(self, sources, dataset_module="datasetInteractionsReadAll",
                 dataset_class="SMI", test_files=False):
        self.sources = [dict(root=str(Path(s["root"]).expanduser().resolve()),
                             class_index=s.get("class_index")) for s in sources]
        roots = [s["root"] for s in self.sources]
        if not roots or len(set(roots)) != len(roots):
            raise ValueError("Provide distinct dataset roots")
        cls = graph_reader_class(dataset_module, dataset_class)
        self.datasets = []
        for source in self.sources:
            kwargs = dict(transform=ClassificationTransform(source["class_index"]))
            if test_files:
                kwargs["test"] = True
            self.datasets.append(cls(source["root"], **kwargs))
        self.ends = np.cumsum([len(d) for d in self.datasets]).tolist()

        self.rows = np.arange(self.ends[-1], dtype=np.int64)

    def __len__(self):
        return len(self.rows)

    def select_rows(self, rows):
        rows = np.asarray(rows)
        if (rows.ndim != 1 or not len(rows) or not np.issubdtype(rows.dtype, np.integer)
                or rows.min() < 0 or rows.max() >= self.ends[-1] or len(np.unique(rows)) != len(rows)):
            raise ValueError("Invalid selection of source graph rows")
        self.rows = rows.copy()

    def restore_rows(self, manifest):
        if manifest.get("sources") != self.sources:
            raise ValueError("Dataset roots differ from the original classification split")
        rows = saved_source_rows(self.datasets, manifest)
        if rows is not None:
            self.select_rows(rows)

    def _locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        index = int(self.rows[index])
        part = bisect_right(self.ends, index)
        return part, index - (0 if part == 0 else self.ends[part - 1])

    def __getitem__(self, index):
        part, local = self._locate(int(index))
        return self.datasets[part][local]

    def sample_id(self, index):
        part, local = self._locate(int(index))
        return dataset_sample_ids(self.datasets[part], self.sources[part]["root"], [local])[0]

    def file_manifest(self):
        result = []
        offset = 0
        for source, ds in zip(self.sources, self.datasets):
            local = self.rows[(self.rows >= offset) & (self.rows < offset + len(ds))] - offset
            if callable(getattr(ds, "file_manifest_for_rows", None)):
                files = ds.file_manifest_for_rows(local)
            else:
                all_files = dataset_file_manifest(ds)
                files = None if all_files is None else [all_files[i] for i in local]
            result.append(dict(**source, files=files))
            offset += len(ds)
        return result

    def labels(self):
        if all(s["class_index"] is not None for s in self.sources):
            classes = [s["class_index"] for s in self.sources]
            return np.asarray(classes, dtype=np.int64)[np.searchsorted(self.ends, self.rows, side="right")]
        labels = []
        for i in range(len(self)):
            target = getattr(self[i], "oligoLabel", None)
            if target is None:
                raise ValueError("Training/calibration needs oligoLabel or four class-specific roots")
            labels.append(int(target.item()))
        return np.asarray(labels, dtype=np.int64)


def classification_targets(data, device):
    label = getattr(data, "oligoLabel", None)
    if label is None:
        raise ValueError("This operation requires known oligoLabel values")
    y = class_indices(label.detach().cpu().numpy(), len(CLASS_NAMES))
    return torch.as_tensor(y, dtype=torch.long, device=device)


def extract_classification(model, loader, device, require_labels=False):
    previous = model.training
    model.eval()
    logits, embeddings, labels = [], [], []
    try:
        with torch.no_grad():
            for batch in loader:
                out = model(batch.x.to(device), batch.edge_index.long().to(device),
                            batch.edge_attr.to(device), batch.batch.to(device), device,
                            return_embeddings=True)
                logits.append(out[2].cpu().numpy())
                embeddings.append(out[3].cpu().numpy())
                if require_labels:
                    labels.append(classification_targets(batch, device).cpu().numpy())
    finally:
        model.train(previous)
    if not logits:
        raise ValueError("Empty classification loader")
    result = dict(logits=np.concatenate(logits), embeddings=np.concatenate(embeddings))
    if require_labels:
        result["labels"] = np.concatenate(labels)
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite classification outputs")
    return result


def classification_metadata(checkpoint_path):
    return dict(task="oligomer_classification", checkpoint_sha256=checkpoint_digest(checkpoint_path),
                class_names=list(CLASS_NAMES), transform=ClassificationTransform().config(),
                embedding="quantile_pool_before_mlp", sample_id_scheme="loader_paths_or_root_row_v2",
                prediction_set_method="class_conditional_LAC")


def write_classification_predictions(folder, name, extracted, diagnostics, ids, diagnostics_path):
    report = diagnostics.predict(extracted["embeddings"], extracted["logits"])
    if len(ids) != len(extracted["logits"]):
        raise ValueError("Sample ID count mismatch")
    frame = pd.DataFrame({"sample_id": ids, "predicted_class": report["predicted_class"]})
    frame["predicted_label"] = [CLASS_NAMES[i] for i in report["predicted_class"]]
    for i, label in enumerate(CLASS_NAMES):
        frame[f"probability_{label}"] = report["probabilities"][:, i]
        frame[f"raw_probability_{label}"] = report["raw_probabilities"][:, i]
    for key in ("confidence", "uncertainty", "normalized_entropy", "prediction_set_size",
                "ood_distance", "ood_p", "latent_support", "nearest_reference_id", "review_required"):
        frame[key] = report[key]
    frame["prediction_set"] = [json.dumps([CLASS_NAMES[j] for j in np.flatnonzero(row)])
                                for row in report["prediction_set"]]
    frame["diagnostics_sha256"] = checkpoint_digest(diagnostics_path)
    if "labels" in extracted:
        frame["true_class"] = extracted["labels"]
        frame["correct"] = frame.predicted_class.to_numpy() == extracted["labels"]
        metrics = classification_metrics(extracted["logits"], extracted["labels"], report,
                                         diagnostics.temperature)
        pd.DataFrame(metrics).to_csv(folder / f"{name}_metrics.csv", index=False)
        reliability = []
        for kind, values in (("raw", report["raw_probabilities"]), ("calibrated", report["probabilities"])):
            reliability.extend(dict(version=kind, **row) for row in reliability_bins(values, extracted["labels"]))
        pd.DataFrame(reliability).to_csv(folder / f"{name}_reliability.csv", index=False)
        confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
        np.add.at(confusion, (extracted["labels"], report["predicted_class"]), 1)
        pd.DataFrame(confusion, index=CLASS_NAMES, columns=CLASS_NAMES).rename_axis("true_class").to_csv(
            folder / f"{name}_confusion.csv")
    frame.to_csv(folder / f"{name}_predictions.csv", index=False)
    return frame
