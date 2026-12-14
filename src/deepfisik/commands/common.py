"""Run directories, group IDs and reproducible graph loaders."""
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def make_loader(dataset, indices, args, shuffle=False):
    return DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                      shuffle=shuffle, num_workers=args.num_workers,
                      generator=torch.Generator().manual_seed(args.seed))


def groups_from_csv(path, n):
    if not path:
        return [str(i) for i in range(n)]
    frame = pd.read_csv(path, dtype={"group_id": str}, keep_default_na=False)
    if set(("dataset_index", "group_id")) - set(frame.columns):
        raise ValueError("Group CSV requires dataset_index,group_id columns")
    frame = frame.sort_values("dataset_index")
    if frame.dataset_index.tolist() != list(range(n)) or (frame.group_id == "").any():
        raise ValueError("Group CSV must cover each dataset index exactly once, with nonempty group IDs")
    return frame.group_id.tolist()


def fresh_folder(path):
    folder = Path(path)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"Choose a new/empty output directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def select_device(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(args.device)
