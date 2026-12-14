"""Train, calibrate and evaluate the DeepFISIK graph models."""
import argparse
import sys
from importlib import import_module

WORKFLOWS = {
    "classification": "standard.scriptPredictOligo",
    "regression": "standard.scriptPredictInteractions",
    "regression-dc": "with_dc.scriptPredictInteractionsDC",
    "evaluate-ood": "common.evaluateRegressionOOD",
}


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(prog="deepfisik-calibrated", description=__doc__,
        epilog="Use WORKFLOW --help to list its commands and options.")
    parser.add_argument("workflow", choices=WORKFLOWS)
    workflow = parser.parse_args(args[:1]).workflow
    module = import_module("." + WORKFLOWS[workflow], package="deepfisik.calibrated")
    return module.main(args[1:])


if __name__ == "__main__":
    sys.exit(main())
