"""Assign each selected classification movie to its parent simulation."""
import csv
from pathlib import Path
import warnings


def _mapping(root):
    path = root / "simulation_id_mapping.csv"
    movie, parent = "movie_id", "source_id"
    if not path.exists():
        path = root / "crop_manifest.csv"
    if not path.exists():
        path = root / "groups.csv"
        if not path.exists():
            return None
        movie, parent = "dataset_index", "group_id"
    result = {}
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if not {movie, parent}.issubset(rows.fieldnames or []):
            # Older filtered movies use parameter indices shared by all copies.
            if {"NewSimulationID", "OriginalParameterIndex"}.issubset(rows.fieldnames or []):
                movie, parent = "NewSimulationID", "OriginalParameterIndex"
            else:
                raise ValueError(f"Missing movie or source columns in {path}")
        for row in rows:
            try:
                key, value = int(row[movie]), int(row[parent])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid movie/source ID in {path} line {rows.line_num}") from exc
            if key < 0 or value < 0 or key in result:
                raise ValueError(f"Invalid or duplicate movie ID {key} in {path}")
            result[key] = value
    return result


def simulation_groups(dataset, supplied=None):
    """Follow actual selection order, including limits and legacy shuffling.

    Explicit group IDs may combine parents, but must never separate siblings.
    """
    groups, missing = [], []
    for source in dataset.manifest:
        root = Path(source["root"])
        mapping = _mapping(root)
        if mapping is None:
            missing.append(root)
        for file in source["files"]:
            movie = int(Path(file["file_name"]).stem.rsplit("_", 1)[1])
            if mapping is not None and movie not in mapping:
                raise ValueError(f"Missing source simulation for movie {movie} in {root}")
            parent = movie if mapping is None else mapping[movie]
            groups.append(f"{source['class_index']}:{parent}")

    if supplied is not None:
        if len(supplied) != len(groups):
            raise ValueError("Expected one group per selected movie")
        assigned = {}
        for parent, group in zip(groups, supplied):
            if assigned.setdefault(parent, group) != group:
                raise ValueError(f"Group assignments separate crops of simulation {parent}")
        return supplied
    if missing:
        if len(missing) != len(dataset.manifest) or any(
            (root / "run.json").exists() or
            (root / "simulationParameters/simulation_parameters_cropped.mat").exists()
            for root in missing
        ):
            raise ValueError(f"Missing simulation mapping for {missing}. Supply --group-csv.")
        warnings.warn("No simulation mappings found. Assuming independent movies. "
                      "For cropped data supply --group-csv.")
        return [str(i) for i in range(len(groups))]
    return groups


def regression_groups(dataset, supplied=None):
    """Keep all crops of each source together in numeric graph order."""
    root = Path(dataset.root)
    mapping = _mapping(root)
    if mapping is None:
        if supplied is None and ((root / "run.json").exists() or
                (root / "simulationParameters/simulation_parameters_cropped.mat").exists()):
            raise ValueError("Missing simulation mapping. Supply --group-csv for cropped movies.")
        return supplied if supplied is not None else [str(i) for i in range(len(dataset))]
    seen, parents = {}, []
    for i, name in enumerate(dataset.processed_file_names):
        movie = int(Path(name).stem.rsplit("_", 1)[1])
        if movie not in mapping:
            raise ValueError(f"Missing parent for movie {movie} in {root}")
        parent = str(mapping[movie])
        if supplied is not None and seen.setdefault(parent, supplied[i]) != supplied[i]:
            raise ValueError(f"Group assignments separate crops of simulation {parent}")
        parents.append(parent)
    return supplied if supplied is not None else parents
