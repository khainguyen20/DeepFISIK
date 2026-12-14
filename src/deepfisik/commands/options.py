"""Command-line options; parsing does not require a GPU or PyTorch."""
import argparse
import os


def regression_parser(default_state="dimer", default_dc=False):
    parser = argparse.ArgumentParser(description="Train or use a calibrated interaction regressor.")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "finetune", "calibrate", "predict", "explain"):
        p = sub.add_parser(command)
        p.add_argument("--state", "--oligomer", choices=("dimer", "trimer", "tetramer"), default=default_state)
        dc = p.add_mutually_exclusive_group()
        dc.add_argument("--with-dc", dest="with_dc", action="store_true")
        dc.add_argument("--no-dc", dest="with_dc", action="store_false")
        p.set_defaults(with_dc=default_dc)
        p.add_argument("--data-root", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--code-dir", action="append", default=[])
        p.add_argument("--dataset-module", default="datasetInteractionsReadAll")
        p.add_argument("--dataset-class", default="SMI")
        p.add_argument("--test-files", action="store_true",
                       help="Read processed/data_test_<integer>.pt instead of data_<integer>.pt")
        p.add_argument("--device", default="auto")
        p.add_argument("--batch-size", type=int, default=200)
        p.add_argument("--num-workers", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--time-step", type=float, default=.1 if command == "train" else None)
        p.add_argument("--feature-schema")
        if command != "train":
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--model-params-csv")
        if command in ("train", "finetune", "calibrate"):
            p.add_argument("--splits", required=command == "calibrate")
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--local-k", type=int, default=30)
            p.add_argument("--alpha", type=float, default=.1)
            p.add_argument("--coverage", choices=["marginal", "joint"], default="marginal",
                           help="Per-target coverage, or simultaneous coverage of all targets")
        if command in ("train", "finetune"):
            p.add_argument("--group-csv")
            p.add_argument("--split-seed", type=int, default=50)
            p.add_argument("--split-fractions", type=float, nargs=4,
                           default=(.80, .05, .10, .05),
                           metavar=("TRAIN", "VALIDATION", "CALIBRATION", "TEST"),
                           help="Default: 0.80 0.05 0.10 0.05; ignored when --splits is supplied")
            if command == "train":
                p.add_argument("--layers", type=int, default=int(os.getenv("MODEL_LAYERS", 7)))
                p.add_argument("--embedding-dim", type=int, default=int(os.getenv("EMB_DIM", 96)))
                p.add_argument("--heads", type=int, default=6)
            p.add_argument("--epochs", type=int, default=100)
            p.add_argument("--patience", type=int, default=20 if command == "finetune" else 10)
            p.add_argument("--min-delta", type=float, default=0.)
            p.add_argument("--learning-rate", type=float, default=1e-5 if command == "finetune" else 1e-4)
            p.add_argument("--weight-decay", type=float, default=.001)
            p.add_argument("--lr-scheduler", choices=("step", "plateau", "none"),
                           default="plateau" if command == "finetune" else "step",
                           help="step: original 15-epoch decay; plateau: validation-loss decay")
            p.add_argument("--lr-patience", type=int, default=5,
                           help="Epoch patience for plateau scheduler")
            p.add_argument("--lr-factor", type=float, default=.5,
                           help="Learning-rate multiplier for plateau scheduler")
            p.add_argument("--min-lr", type=float, default=1e-7,
                           help="Minimum learning rate for plateau scheduler")
        if command == "predict":
            p.add_argument("--diagnostics", required=True)
            p.add_argument("--labels", action="store_true", help="Also evaluate known simulation labels")
        if command == "explain":
            p.add_argument("--graph-index", type=int, required=True)
            p.add_argument("--steps", type=int, default=64)
            p.add_argument("--baselines")
    return parser


def classification_parser():
    parser = argparse.ArgumentParser(description="Train or use the calibrated four-class oligomer classifier.")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "calibrate", "predict"):
        p = sub.add_parser(command)
        p.add_argument("--data-root", help="Mixed labeled graphs, or unlabeled prediction graphs")
        for label in ("monomer", "dimer", "trimer", "tetramer"):
            p.add_argument(f"--{label}-root")
        p.add_argument("--out", required=True)
        p.add_argument("--code-dir", action="append", default=[])
        p.add_argument("--dataset-module", default="datasetInteractionsReadAll")
        p.add_argument("--dataset-class", default="SMI")
        p.add_argument("--test-files", action="store_true")
        p.add_argument("--device", default="auto")
        p.add_argument("--batch-size", type=int, default=200)
        p.add_argument("--num-workers", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        if command != "train":
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--model-params-csv")
        if command in ("train", "calibrate"):
            p.add_argument("--splits", required=command == "calibrate")
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--alpha", type=float, default=.1)
        if command == "train":
            p.add_argument("--group-csv")
            p.add_argument("--samples-per-class", type=int,
                           help="Graphs per state before splitting (four roots: 5000, mixed root: all). 0 uses all.")
            p.add_argument("--sample-seed", type=int, default=42)
            p.add_argument("--split-fractions", type=float, nargs=4, default=(.80, .05, .10, .05),
                           metavar=("TRAIN", "VALIDATION", "CALIBRATION", "TEST"))
            p.add_argument("--split-seed", type=int, default=50)
            p.add_argument("--layers", type=int, default=int(os.getenv("MODEL_LAYERS", 7)))
            p.add_argument("--embedding-dim", type=int, default=int(os.getenv("EMB_DIM", 96)))
            p.add_argument("--heads", type=int, default=6)
            p.add_argument("--epochs", type=int, default=100)
            p.add_argument("--patience", type=int, default=10)
            p.add_argument("--min-delta", type=float, default=0.)
            p.add_argument("--learning-rate", type=float, default=1e-4)
            p.add_argument("--weight-decay", type=float, default=.001)
        if command == "predict":
            p.add_argument("--diagnostics", required=True)
            p.add_argument("--labels", action="store_true", help="Evaluate known simulation labels")
            p.add_argument("--class-label", type=int, choices=range(4),
                           help="Only for a known single-class simulation root; never guess for experiments")
    return parser
