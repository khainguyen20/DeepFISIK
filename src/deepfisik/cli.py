"""Public command dispatcher for classification, regression and OOD evaluation."""
import argparse
from datetime import datetime
import math
from pathlib import Path
import sys

from deepfisik.commands.options import classification_parser, regression_parser
from deepfisik.data.regression_schema import RegressionSpec


def run(workflow, argv, default_state="dimer"):
    if workflow == "evaluate-ood":
        from deepfisik.commands.evaluate_ood import main
        return main(argv)
    classifier = workflow == "classification"
    parser = classification_parser() if classifier else regression_parser(default_state, workflow == "regression-dc")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers nonnegative")
    if classifier:
        from deepfisik.commands import classification as task
        handlers = {"train": task.train_command, "calibrate": task.calibrate_command,
                    "predict": task.predict_command}
    else:
        args.spec = RegressionSpec(args.state, args.with_dc)
        if args.time_step is not None and (not math.isfinite(args.time_step) or args.time_step <= 0):
            parser.error("--time-step must be finite and positive")
        from deepfisik.commands import regression as task
        handlers = {"train": task.train_command, "finetune": task.train_command,
                    "calibrate": task.calibrate_command, "predict": task.inference_command,
                    "explain": task.explain_command}
    from deepfisik.commands.common import select_device
    return handlers[args.command](args, select_device(args))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", choices=("classification", "regression", "regression-dc", "evaluate-ood"))
    return run(parser.parse_args(argv[:1]).workflow, argv[1:])


def launch(command, state, argv=None):
    """Named scripts supply the task; training without input roots uses the bundled demo."""
    args = list(sys.argv[1:] if argv is None else argv)
    classifier = state == "classification"
    workflow = "classification" if classifier else "regression-dc"
    options = {arg.split("=", 1)[0] for arg in args}
    if not classifier:
        selection = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        selection.add_argument("--state", "--oligomer", choices=("dimer", "trimer", "tetramer"), default=state)
        state = selection.parse_known_args(args)[0].state
    defaults = []
    if command == "train" and not any(option.endswith("-root") for option in options):
        datasets = Path(__file__).resolve().parents[2] / "Datasets" / "Images"
        if classifier:
            for label in ("monomer", "dimer", "trimer", "tetramer"):
                defaults.extend([f"--{label}-root", str(datasets / f"{label.title()}Dataset")])
            defaults.extend(["--samples-per-class", "0"])
        else:
            defaults.extend(["--data-root", str(datasets / f"{state.title()}Dataset"), "--local-k", "2"])
        defaults.extend(["--split-fractions", ".4", ".2", ".3", ".1",
                         "--alpha", ".25", "--k", "2", "--device", "cpu", "--epochs", "1",
                         "--layers", "0", "--embedding-dim", "24", "--heads", "2", "--batch-size", "1"])
    if command == "train" and "--out" not in options:
        variant = "classification" if classifier else state + ("_no_dc" if "--no-dc" in options else "_dc")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        defaults.extend(["--out", str(Path("runs") / f"{variant}_{stamp}")])
    return run(workflow, [command, *defaults, *args], state if not classifier else "dimer")


def predict_classification(argv=None):
    return launch("predict", "classification", argv)


def predict_dimer(argv=None):
    return launch("predict", "dimer", argv)


def predict_tetramer(argv=None):
    return launch("predict", "tetramer", argv)


def predict_trimer(argv=None):
    return launch("predict", "trimer", argv)


def train_classification(argv=None):
    return launch("train", "classification", argv)


def train_dimer(argv=None):
    return launch("train", "dimer", argv)


def train_tetramer(argv=None):
    return launch("train", "tetramer", argv)


def train_trimer(argv=None):
    return launch("train", "trimer", argv)


if __name__ == "__main__":
    main()
