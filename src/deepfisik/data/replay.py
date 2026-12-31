"""Mix independent new dimer graphs with a subset of the source run's training graphs."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from deepfisik.data.splits import make_splits, validate_splits
from deepfisik.data.interaction_labels import DIMER_TARGETS as TARGETS
from deepfisik.data.provenance import checkpoint_digest
from deepfisik.data.processed import load_graph_file
from deepfisik.inference.regression import physical_targets


# The original tensor-only Plateau dataset has a verified label export.
PLATEAU_SPLITS_SHA256 = "8dd04160faaca3b95e7591286b25c9ea7d7a23a2683aaaaab6251d9d9a611b2e"
PLATEAU_LABELS_SHA256 = "ad1d3019c20080f0a462ff952e8fd493ca6e2221efae91cfbd2da9e01a79d589"
FEATURES = ("x", "edge_index", "edge_attr")


def new_groups(dataset, original=None):
    """Read the final movie IDs, never the unfiltered candidate row numbers."""
    root = Path(dataset.root)
    prepared = root / "dataset.json"
    if prepared.is_file():
        config = json.loads(prepared.read_text())
        if config.get("state") != "dimer":
            raise ValueError("Replay requires prepared dimer simulations")
        if original is not None and (original / "dataset.json").is_file():
            old = json.loads((original / "dataset.json").read_text())
            if config.get("input_sha256") == old.get("input_sha256"):
                raise ValueError("Replay requires independent simulations, not a copy of the training CSV")
        parent_limit = None
    else:
        if not (root / "run.json").is_file():
            raise ValueError("Use deepfisik prepare --state dimer or a completed pipeline dataset for replay")
        config = json.loads((root / "run.json").read_text())
        if config.get("size") != 2 or config.get("oligomer") != "dimer":
            raise ValueError("Replay requires a new dimer pipeline dataset")
        parent_limit = config["simulations"]
    if original is not None and root.resolve() == original.resolve():
        raise ValueError("Replay needs an independent dataset")
    if not prepared.is_file() and not (root / "finish.done").is_file():
        raise ValueError("Wait until the new dataset has finished graph generation")
    schema = Path("graph_summary/preprocessing.json")
    if original is not None and json.loads((root / schema).read_text()) != json.loads((original / schema).read_text()):
        raise ValueError("New and original dimer graph preprocessing differs")
    parents = {}
    with (root / "simulation_id_mapping.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            movie, parent = int(row["movie_id"]), int(row["source_id"])
            if (movie < 0 or movie in parents or parent < 0 or
                    (parent_limit is not None and parent >= parent_limit)):
                raise ValueError("Invalid movie or parent in simulation_id_mapping.csv")
            parents[movie] = parent
    ids = [int(Path(name).stem.split("_")[-1]) for name in dataset.processed_file_names]
    if set(ids) != set(parents) or len(ids) != len(parents):
        raise ValueError("Movie files do not match the simulation mapping")
    return [f"new:{parents[i]}" for i in ids]


def choose_replay(groups, training, n_new, fraction, seed):
    """Choose one random graph per sampled parent; smaller mixes are nested."""
    if not 0 <= fraction < 1:
        raise ValueError("--replay-fraction must be in [0, 1)")
    count = round(n_new * fraction / (1 - fraction))
    if fraction and not count:
        raise ValueError("Requested replay rounds to zero graphs")
    by_parent = {}
    for i in training:
        by_parent.setdefault(groups[i], []).append(i)
    if count > len(by_parent):
        raise ValueError(f"Requested {count} replay graphs but only {len(by_parent)} training parents")
    rng = np.random.default_rng(seed)
    candidates = list(by_parent.values())
    return [int(rng.choice(candidates[j])) for j in rng.permutation(len(candidates))[:count]]


def source_data(info):
    path = Path(info["source_splits"])
    if checkpoint_digest(path) != info["source_splits_sha256"]:
        raise ValueError("Replay split file differs from the source checkpoint")
    source = json.loads(path.read_text())
    n = source["dataset_length"]
    if len(source["groups"]) != n or len(source["dataset_files"]) != n:
        raise ValueError("Original file inventory does not match training split")
    validate_splits(source["splits"], n, source["groups"])
    if source.get("replay", {}).get("source_indices"):
        raise ValueError("For replay, start from the original single-dataset training run")
    if not info.get("labels"):
        return source, None
    labels = Path(info["labels"])
    expected = info["labels_sha256"]
    if info["source_splits_sha256"] == PLATEAU_SPLITS_SHA256:
        expected = PLATEAU_LABELS_SHA256
    if checkpoint_digest(labels) != expected or expected != info["labels_sha256"]:
        raise ValueError("The original dimer label table has changed")
    with labels.open(newline="") as stream:
        header = next(csv.reader(stream), [])
        if header[:6] not in (["dataset_index", "group_id", "AP", "DR", "RD", "LF"],
                              ["dataset_index", "group_id", "AP2", "DR2", "RD", "LF"]):
            raise ValueError("Expected dataset_index,group_id,AP2,DR2,RD,LF in the replay label table")
        table = np.loadtxt(stream, delimiter=",", ndmin=2, usecols=range(6))
    if (len(table) != n or not np.array_equal(table[:, 0], np.arange(n))
            or not np.array_equal(table[:, 1], np.asarray(source["groups"], dtype=int))):
        raise ValueError("Replay labels and source simulation groups must match the original split")
    return source, table


class MixedDimers(torch.utils.data.Dataset):
    """Append selected old training examples lazily. The graph files stay unchanged."""
    def __init__(self, new, transform, source, table, selected):
        self.new = new
        self.transform = transform
        self.selected = selected
        self.paths = []
        self.files = new.file_manifest()
        self.labels = None if table is None else torch.tensor(table[selected, 2:6], dtype=torch.float32)
        for i in selected:
            name = source["dataset_files"][i]["file_name"]
            if Path(name).name != name or not name.startswith("data_") or not name.endswith(".pt"):
                raise ValueError("Invalid source graph filename")
            if table is not None and name != f"data_{i}.pt":
                raise ValueError("External label tables require contiguous movie IDs starting at zero")
            path = Path(source["dataset_root"]) / "processed" / name
            st = path.stat()
            record = dict(file_name=name, size_bytes=st.st_size, mtime_ns=st.st_mtime_ns)
            if record != source["dataset_files"][i]:
                raise ValueError(f"Original training graph changed: {path}")
            self.files.append(dict(record, source="replay"))
            self.paths.append(path)

    def __len__(self):
        return len(self.new) + len(self.selected)

    def file_manifest(self):
        return self.files

    def sample_id(self, i):
        if i < len(self.new):
            return self.new.sample_id(i)
        return str(self.paths[i - len(self.new)].resolve())

    def __getitem__(self, i):
        if i < len(self.new):
            graph = self.new[i]  # The new loader already applied GraphTransform.
        else:
            j = i - len(self.new)
            fields = load_graph_file(self.paths[j])
            if self.labels is None:
                graph = fields if isinstance(fields, Data) else Data(**fields)
                if not any(key in graph for key in ("AP2", "AP1", "AP")):
                    raise ValueError("Source graphs have no regression labels. Supply --replay-labels.")
            else:
                if not isinstance(fields, dict) or set(fields) != set(FEATURES):
                    raise ValueError("Use --replay-labels only for tensor-only source graphs")
                graph = Data(**fields)
                for key, y in zip(TARGETS, self.labels[j]):
                    graph[key] = y.reshape(1)
            graph = self.transform(graph)
        # The transform has validated the class and retained just the four targets.
        if (physical_targets(graph, "cpu").shape != (1, 4) or graph.x.shape[1] != 3
                or graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2
                or graph.edge_index.dtype != torch.long or graph.edge_attr.shape != (graph.edge_index.shape[1], 4)):
            raise ValueError(f"Incompatible dimer graph: {self.sample_id(i)}")
        return Data(**{k: graph[k] for k in FEATURES + TARGETS})


def prepare_replay(new, transform, args, source_meta):
    if args.splits or args.group_csv or args.test_files:
        raise ValueError("Use --replay-fraction with the new pipeline root and its automatic groups, "
                         "without --splits, --group-csv or --test-files")
    if not 0 <= args.replay_fraction < 1:
        raise ValueError("--replay-fraction must be in [0, 1)")
    if not args.replay_fraction:
        groups = new_groups(new)
        splits = make_splits(len(new), args.split_seed, groups, args.split_fractions)
        return new, groups, splits, dict(source_indices=[], fraction=0)
    info = dict(source_splits=str(Path(args.checkpoint).resolve().with_name("splits.json")),
                source_splits_sha256=source_meta.get("splits_sha256"), fraction=args.replay_fraction)
    if getattr(args, "replay_labels", None):
        labels = Path(args.replay_labels).expanduser().resolve()
        info.update(labels=str(labels), labels_sha256=checkpoint_digest(labels))
    source, table = source_data(info)
    original = Path(source["dataset_root"])
    if not source_meta.get("dataset_root") or original.resolve() != Path(source_meta["dataset_root"]).resolve():
        raise ValueError("Replay root must match the source checkpoint")
    groups = new_groups(new, original)
    splits = make_splits(len(new), args.split_seed, groups, args.split_fractions)
    selected = choose_replay(source["groups"], source["splits"]["train"],
                             len(splits["train"]), args.replay_fraction, args.split_seed)
    info["source_indices"] = selected
    mixed = MixedDimers(new, transform, source, table, selected)
    groups.extend(f"old:{source['groups'][i]}" for i in selected)
    splits["train"].extend(range(len(new), len(mixed)))
    validate_splits(splits, len(mixed), groups)
    if selected:
        mixed[len(new)]  # Preflight one original graph before creating a training run.
    return mixed, groups, splits, info


def restore_replay(new, transform, manifest):
    """Reconstruct a checkpoint's exact calibration reference set without resampling."""
    info = manifest["replay"]
    if info["fraction"] == 0:
        if info["source_indices"] or manifest["groups"] != new_groups(new):
            raise ValueError("New-only split membership changed")
        return new
    source, table = source_data(info)
    selected = info["source_indices"]
    if not set(selected).issubset(source["splits"]["train"]):
        raise ValueError("Replay contains indices outside the original training split")
    old_groups = [f"old:{source['groups'][i]}" for i in selected]
    if (len(set(old_groups)) != len(selected) or
            manifest["groups"] != new_groups(new, Path(source["dataset_root"])) + old_groups or
            not set(range(len(new), len(new) + len(selected))).issubset(manifest["splits"]["train"])):
        raise ValueError("Replay membership or source groups changed")
    return MixedDimers(new, transform, source, table, selected)
