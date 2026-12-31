"""Fast detection graphs with the archived intensity equations."""
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

COLUMNS = ("Frame", "X", "Y", "Intensity")

EDGE_COLUMNS = ("distance_over_radius", "decrease", "unchanged", "increase")


@dataclass(frozen=True)
class GraphConfig:
    pixel_size_um: float = 0.081
    radius_um: float = 1.5
    imean: float = 0.0022
    # Applied by the dataset after loading the pixel-space graph.
    normalize_xy: bool = False

    def __post_init__(self):
        if not isinstance(self.normalize_xy, bool):
            raise TypeError("normalize_xy must be a boolean")
        for name, value in self.graph_settings().items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    @property
    def radius_px(self):
        return self.radius_um / self.pixel_size_um

    def graph_settings(self):
        settings = asdict(self)
        settings.pop("normalize_xy")
        return settings

    def metadata(self):
        """Model inputs, including the optional transform restored from a checkpoint."""
        meta = self.graph_metadata()
        if self.normalize_xy:
            meta["settings"]["normalize_xy"] = True
            meta["node"] = ["x_minmax", "y_minmax", "intensity_minmax"]
        return meta

    def graph_metadata(self):
        """Stored graphs always use pixels. Keep existing cache keys unchanged."""
        return dict(
            version="archived_gaussian_v1",
            settings=self.graph_settings(),
            node=["x_px", "y_px", "intensity_minmax"],
            edge=list(EDGE_COLUMNS),
            neighbors="successive_observed_frames_forward_union_top3_strict_radius",
            intensity_kernel=(
                "exp(-3 * (I_target - I_source - n * Imean)^2 / Imean^2), "
                "max over n=-10..-1, 0, 1..10"
            ),
        )


def read_detections(path):
    """Read one movie. Preserve the input order within each frame."""
    table = pd.read_csv(path, usecols=lambda c: c in COLUMNS or c == "Movie")
    return detection_array(table, path)


def detection_array(table, path):
    """Extract four detection columns from one movie, excluding all labels."""
    if not set(COLUMNS).issubset(table.columns):
        raise ValueError(f"{path}: required columns {COLUMNS}")
    if len(table) < 2:
        raise ValueError(f"{path}: need at least two detections")
    if "Movie" in table and (table.Movie.isna().any() or table.Movie.nunique() != 1):
        raise ValueError(f"{path}: expected exactly one movie per CSV")
    a = table[list(COLUMNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(a).all() or (a[:, 0] < 0).any() or (a[:, 0] % 1 != 0).any():
        raise ValueError(f"{path}: detections must be finite with nonnegative integer frames")
    if np.any(np.diff(a[:, 0]) < 0):
        a = a[a[:, 0].argsort(kind="stable")]
    return a


def adjacent_edges(frame, xy, radius):
    """Union of the three nearest targets per source and sources per target.

    Like the archived generators, link successive observed frames even across gaps.
    Indices always address the complete node array, including isolated nodes.
    """
    bounds = np.r_[0, np.flatnonzero(np.diff(frame)) + 1, len(frame)]
    pairs = []
    for lo, mid, hi in zip(bounds, bounds[1:], bounds[2:]):
        for left, right, reverse in (
            (slice(lo, mid), slice(mid, hi), False),
            (slice(mid, hi), slice(lo, mid), True),
        ):
            d, neighbors = cKDTree(xy[right]).query(xy[left], k=3, distance_upper_bound=radius)
            rows, cols = np.nonzero(d < radius)
            u = rows + left.start
            v = neighbors[rows, cols] + right.start
            pairs.append((v, u) if reverse else (u, v))
    if not pairs:
        return np.empty((2, 0), dtype=np.int64)
    src, dst = np.concatenate(pairs, axis=1)
    # One copy of each directed edge, in deterministic node order.
    return np.array(divmod(np.unique(src * len(frame) + dst), len(frame)), dtype=np.int64)


def node_features(xy, intensity):
    """Archived pixel positions and per-movie min-max intensity."""
    span = np.ptp(intensity)
    scaled = (intensity - intensity.min()) / span if span else np.zeros_like(intensity)
    return np.column_stack((xy, scaled))


def intensity_features(delta, imean):
    """Archived maxima over the ten negative and ten positive Gaussian peaks."""
    # The closest center gives the maximum for a set of equal-width Gaussians.
    steps = np.rint(delta / imean)
    negative = np.clip(steps, -10, -1)
    positive = np.clip(steps, 1, 10)

    def score(n):
        return np.exp(-3.0 * (delta - n * imean) ** 2 / imean**2)

    return np.column_stack((score(negative), score(0), score(positive)))


def build_graph(path, config):
    """Return archived nodes, forward indices and four archived edge features."""
    return graph_arrays(read_detections(Path(path)), config, path)


def graph_arrays(a, config, path="movie"):
    """Build the shared graph representation from a validated detection array."""
    xy, intensity = a[:, 1:3], a[:, 3]
    x = node_features(xy, intensity)
    index = adjacent_edges(a[:, 0], xy, config.radius_px)
    src, dst = index
    distance = np.linalg.norm(xy[dst] - xy[src], axis=1)
    delta = intensity[dst] - intensity[src]
    scores = intensity_features(delta, config.imean)
    edge = np.column_stack((distance / config.radius_px, scores))
    x, edge = x.astype(np.float32), edge.astype(np.float32)
    if not (np.isfinite(x).all() and np.isfinite(edge).all()):
        raise ValueError(f"{path}: nonfinite graph features")
    return x, index, edge
