"""Classify oligomer states and estimate interaction parameters from single-molecule data."""
import argparse
from importlib import import_module
import sys


COMMANDS = {
    "doctor": "Check this environment and load an example graph",
    "demo": "Run a short CPU example with the included detection data",
    "prepare": "Turn a detection CSV into graphs for either task",
    "classification": "Train a four-class classifier or predict oligomer states",
    "regression": "Train or use a regressor (dimer by default)",
    "evaluate-ood": "Compare in-distribution and shifted prediction tables",
}


def main(argv=None):
    """Defer graph imports until a task is selected, including on incomplete installs."""
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(
        prog="deepfisik", description=__doc__,
        epilog="Work in progress. No pretrained weights are included. New here? Run deepfisik demo.",
    )
    sub = parser.add_subparsers(dest="task", metavar="COMMAND")
    for name, help_text in COMMANDS.items():
        sub.add_parser(name, help=help_text)
    if not argv:
        parser.print_help()
        return
    task = parser.parse_args(argv[:1]).task
    try:
        command = import_module("deepfisik.commands." + task.replace("-", "_"))
        command.main(argv[1:])
    except (ValueError, FileNotFoundError, NotADirectoryError, FileExistsError) as exc:
        parser.error(str(exc))
    except ImportError as exc:
        parser.error(f"Cannot load {task}: {exc}. Run deepfisik doctor to check the installation.")
