"""Build graph files from a table of single-molecule detections."""
import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from deepfisik.commands.common import fresh_folder, write_json
from deepfisik.data.graphs import COLUMNS, GraphConfig, detection_array, graph_arrays
from deepfisik.data.interaction_labels import INTERACTION_FIELDS
from deepfisik.data.provenance import checkpoint_digest
from deepfisik.data.regression_schema import RegressionSpec


def example_path(name):
    return Path(__file__).resolve().parents[1] / "examples" / f"{name}.csv"


def _ids(values, name):
    numbers = pd.to_numeric(values, errors="coerce")
    if (not np.isfinite(numbers).all() or (numbers < 0).any() or
            (numbers % 1 != 0).any() or (numbers >= 2**63).any()):
        raise ValueError(f"{name} must contain nonnegative integer IDs")
    return numbers.astype("int64")


def _targets(table, state, movie):
    """Use simulation labels only when requested. Never add them to graph features."""
    spec = RegressionSpec(state)
    other = set(INTERACTION_FIELDS["tetramer"]) - set(spec.targets)
    conflicts = (other | {"AP1", "DR1"}) & set(table.columns)
    if conflicts:
        raise ValueError(f"Unexpected kinetic fields for {state}: {sorted(conflicts)}. Check --state.")
    missing = set(spec.targets) - set(table.columns)
    if missing:
        raise ValueError(f"Missing {state} targets: {', '.join(sorted(missing))}. "
                         "Omit --state to prepare unlabeled data.")
    result = {}
    for name in spec.targets:
        column = pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(column).all() or not np.all(column == column[0]):
            raise ValueError(f"Movie {movie} needs one constant finite {name} value")
        value = float(column[0])
        if value < 0 or ((name.startswith("AP") or name == "LF") and value > 1):
            raise ValueError(f"Movie {movie} has an out-of-range {name} value")
        result[name] = torch.tensor([value], dtype=torch.float32)
    return result


def movie_graphs(path, config, state=None):
    """Yield the movie ID, parent simulation ID and feature/target tensors."""
    table = pd.read_csv(path)
    if table.empty or not set(COLUMNS).issubset(table.columns):
        raise ValueError("Supply a nonempty CSV with Frame, X, Y and Intensity columns")
    if "Movie" not in table:
        table["Movie"] = 0
    table["Movie"] = _ids(table["Movie"], "Movie")
    if "SourceID" in table:
        table["SourceID"] = _ids(table["SourceID"], "SourceID")
    for movie, rows in table.groupby("Movie", sort=True):
        parent = int(movie)
        if "SourceID" in rows:
            if rows.SourceID.nunique() != 1:
                raise ValueError(f"Movie {movie} maps to more than one SourceID")
            parent = int(rows.SourceID.iloc[0])
        name = f"{path}, movie {movie}"
        detections = detection_array(rows, name)
        x, edges, attr = graph_arrays(detections, config, name)
        if edges.shape[1] == 0:
            raise ValueError(f"Movie {movie} has no edges. Check frames, coordinates and pixel size.")
        if np.any(np.ptp(x[:, :2], axis=0) <= 0):
            raise ValueError(f"Movie {movie} needs variation in both X and Y")
        graph = dict(x=torch.from_numpy(x), edge_index=torch.from_numpy(edges),
                     edge_attr=torch.from_numpy(attr))
        if state:
            graph.update(_targets(rows, state, movie))
        yield int(movie), parent, graph


def prepare(path, destination, state=None, config=None):
    """Finish validation and conversion in a temporary directory before publishing."""
    config = config or GraphConfig()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Detection CSV not found: {path}")
    out = fresh_folder(destination)
    with tempfile.TemporaryDirectory(prefix=".graphs-", dir=out) as tmp:
        staged = Path(tmp)
        (staged / "processed").mkdir()
        summary = staged / "graph_summary"
        summary.mkdir()
        write_json(summary / "preprocessing.json", config.graph_metadata())
        parents = set()
        with (staged / "simulation_id_mapping.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["movie_id", "source_id"])
            for count, (movie, parent, graph) in enumerate(movie_graphs(path, config, state), 1):
                writer.writerow([movie, parent])
                parents.add(parent)
                torch.save(graph, staged / "processed" / f"data_{movie}.pt")
        write_json(staged / "dataset.json", dict(state=state, movies=count,
                   parent_count=len(parents), input_sha256=checkpoint_digest(path)))
        for name in ("simulation_id_mapping.csv", "graph_summary", "processed", "dataset.json"):
            (staged / name).rename(out / name)
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(prog="deepfisik prepare", description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="CSV with Frame, X, Y, Intensity and optional Movie and SourceID")
    inputs.add_argument("--example", choices=("monomer", *INTERACTION_FIELDS, "unlabeled"),
                        help="Use a bundled CSV, including its regression targets when available")
    parser.add_argument("--out", type=Path, required=True, help="New or empty dataset directory")
    parser.add_argument("--state", choices=tuple(INTERACTION_FIELDS),
                        help="Read regression targets for this state. Omit for classification or unknown data.")
    parser.add_argument("--pixel-size-um", type=float, default=GraphConfig.pixel_size_um,
                        help="Pixel size in micrometers")
    parser.add_argument("--radius-um", type=float, default=GraphConfig.radius_um,
                        help="Edge search radius in micrometers")
    parser.add_argument("--imean", type=float, default=GraphConfig.imean,
                        help="Single-emitter intensity scale")
    args = parser.parse_args(argv)
    if args.example:
        if args.state and args.state != args.example:
            parser.error("The example and --state do not match")
        args.input = example_path(args.example)
        args.state = args.example if args.example in INTERACTION_FIELDS else None
    config = GraphConfig(args.pixel_size_um, args.radius_um, args.imean)
    count = prepare(args.input, args.out, args.state, config)
    print(f"Prepared {count} graphs in {args.out / 'processed'}")
