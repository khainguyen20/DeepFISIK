"""Try both tasks on CPU using short movie excerpts. No pretrained weights required."""
import argparse
from contextlib import redirect_stdout
from pathlib import Path
import warnings

import torch
import pandas as pd

from deepfisik.commands import classification, regression
from deepfisik.commands.common import fresh_folder
from deepfisik.commands.prepare import example_path, prepare
from deepfisik.data.interaction_labels import INTERACTION_FIELDS


def build_examples(root):
    """Build the processed inputs for all examples from the packaged CSVs."""
    for name in ("monomer", *INTERACTION_FIELDS, "unlabeled"):
        prepare(example_path(name), root / name, name if name in INTERACTION_FIELDS else None)


def run_demo(destination, state="dimer"):
    """Train small models and apply them to the same independent, unlabeled example."""
    folder = fresh_folder(destination)
    graphs = folder / "graphs"
    print(f"Writing the example to {folder}")
    print("These short movies and one training epoch demonstrate the workflow only.")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        build_examples(graphs)
        print("Prepared 40 labeled examples and one separate unlabeled movie.")
        training = [
            "--epochs", "1", "--layers", "1", "--embedding-dim", "12", "--heads", "3",
            "--batch-size", "4", "--device", "cpu", "--k", "2", "--alpha", ".25",
            "--split-fractions", ".4", ".2", ".3", ".1",
        ]
        for name, task in (("classification", classification), ("regression", regression)):
            run = folder / name
            source = graphs if task is classification else graphs / state
            extra = [] if task is classification else ["--state", state]
            train_args = [] if task is classification else ["--local-k", "2"]
            print(f"Running {name} …", flush=True)
            with (folder / f"{name}.log").open("w") as log, redirect_stdout(log), warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter("always")
                task.main(["train", "--data-root", str(source), "--out", str(run),
                           *training, *extra, *train_args])
                task.main(["predict", "--run", str(run), "--device", "cpu",
                           "--data-root", str(graphs / "unlabeled"), "--out", str(run / "example"), *extra])
                for item in notes:
                    print(item.message)
            held_out = pd.read_csv(run / "test_predictions.csv")
            print(f"  {len(held_out)} held-out predictions in {run / 'test_predictions.csv'}")
            print(f"  Unlabeled prediction in {run / 'example/input_predictions.csv'}")
    finally:
        torch.set_num_threads(old_threads)
    print("Demo complete. Samples are too small to interpret uncertainty or accuracy.")
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(prog="deepfisik demo", description=__doc__)
    parser.add_argument("--out", type=Path, help="Use a new or empty folder (default runs/demo)")
    parser.add_argument("--state", choices=tuple(INTERACTION_FIELDS), default="dimer",
                        help="Regression example to train (default dimer)")
    args = parser.parse_args(argv)
    out = args.out or Path("runs/demo")
    if args.out is None:
        count = 1
        while out.exists():
            count += 1
            out = Path(f"runs/demo-{count}")
    run_demo(out, args.state)
