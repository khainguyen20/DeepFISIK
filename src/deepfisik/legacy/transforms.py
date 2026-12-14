from pathlib import Path
import torch

DATASETS_DIR = Path("Datasets")

DEFAULT_OLIGO_ROOTS = (
    str(DATASETS_DIR / "Images" / "MonomerDataset"),
    str(DATASETS_DIR / "Images" / "DimerDataset"),
    str(DATASETS_DIR / "Images" / "TrimerDataset"),
    str(DATASETS_DIR / "Images" / "TetramerDataset"),
)

DEFAULT_INTERACTION_ROOTS = {
    "dimer": [str(DATASETS_DIR / "PureSimulations" / "DimerDataset")],
    "trimer": [str(DATASETS_DIR / "PureSimulations" / "TrimerDataset")],
    "tetramer": [str(DATASETS_DIR / "PureSimulations" / "TetramerDataset")],
}


def _transform_xy(data):
    """Normalize the X/Y node coordinates to the unit interval."""
    x = data.x[:, :3].clone()
    min_x = torch.min(x[:, 0])
    max_x = torch.max(x[:, 0])
    min_y = torch.min(x[:, 1])
    max_y = torch.max(x[:, 1])

    if max_x > min_x:
        x[:, 0] = (x[:, 0] - min_x) / (max_x - min_x)
    if max_y > min_y:
        x[:, 1] = (x[:, 1] - min_y) / (max_y - min_y)

    data.x = x
    return data

OLIGO_META_ATTRS = ["AP", "AP1", "AP2", "AP3", "AP4", "DR", "DR1", "DR2", "DR3", "DR4"]

def strip_oligo_meta(data):
    for attr in OLIGO_META_ATTRS:
        if hasattr(data, attr):
            delattr(data, attr)
    return data


def transform_monomer(data):
    """Prepare a graph sample for the monomer classification label."""
    data = _transform_xy(data)
    data = strip_oligo_meta(data)
    data.oligoLabel = torch.tensor([1, 0, 0, 0]).reshape(1, 4)
    return data


def transform_dimer(data):
    """Prepare a graph sample for the dimer classification label."""
    data = _transform_xy(data)
    data = strip_oligo_meta(data)
    data.oligoLabel = torch.tensor([0, 1, 0, 0]).reshape(1, 4)
    return data


def transform_trimer(data):
    """Prepare a graph sample for the trimer classification label."""
    data = _transform_xy(data)
    data = strip_oligo_meta(data)
    data.oligoLabel = torch.tensor([0, 0, 1, 0]).reshape(1, 4)
    return data


def transform_tetramer(data):
    """Prepare a graph sample for the tetramer classification label."""
    data = _transform_xy(data)
    data = strip_oligo_meta(data)
    data.oligoLabel = torch.tensor([0, 0, 0, 1]).reshape(1, 4)
    return data


def NormalizeCoordinates(data):
    """Normalize node coordinates for the interaction-regression datasets."""
    x = data.x[:, :3].clone()
    min_x = torch.min(x[:, 0])
    max_x = torch.max(x[:, 0])
    min_y = torch.min(x[:, 1])
    max_y = torch.max(x[:, 1])

    if max_x > min_x:
        x[:, 0] = (x[:, 0] - min_x) / (max_x - min_x)
    if max_y > min_y:
        x[:, 1] = (x[:, 1] - min_y) / (max_y - min_y)

    data.x = x
    return data
