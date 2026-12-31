"""Run directories, group IDs and reproducible graph loaders."""
import json
from pathlib import Path
import pandas as pd


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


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


def add_checkpoint_options(parser, command):
    if command == "predict":
        choice = parser.add_mutually_exclusive_group(required=True)
        choice.add_argument("--run", help="Training folder with the checkpoint and matching diagnostics")
        choice.add_argument("--checkpoint", help="Explicit checkpoint path, paired with --diagnostics")
        parser.add_argument("--diagnostics", help="Diagnostic .npz for an explicit --checkpoint")
    else:
        parser.add_argument("--checkpoint", required=True, help="Path to best_checkpoint.pt")


def resolve_prediction(args, parser, task):
    if args.command != "predict":
        return
    if args.run:
        if args.diagnostics:
            parser.error("Use --run by itself, or --checkpoint with --diagnostics")
        folder = Path(args.run)
        args.checkpoint = str(folder / "best_checkpoint.pt")
        args.diagnostics = str(folder / f"{task}_diagnostics.npz")
    elif not args.diagnostics:
        parser.error("Supply matching --diagnostics, or use --run with the training folder")
