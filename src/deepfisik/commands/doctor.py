"""Check installed packages and load example data without writing files."""
import argparse
from importlib import import_module
import platform
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="deepfisik doctor", description=__doc__)
    parser.parse_args(argv)
    print(f"Python {platform.python_version()} ({sys.executable})")
    failed = []
    for package in ("torch", "torch_geometric", "numpy", "pandas", "scipy", "sklearn"):
        try:
            module = import_module(package)
            print(f"  {package} {module.__version__}")
        except (ImportError, OSError, RuntimeError) as exc:
            print(f"  {package} unavailable: {exc}")
            failed.append(package)
    if failed:
        parser.error("Check your active environment and follow docs/installation.md.")
    import torch
    from deepfisik.commands.prepare import example_path, movie_graphs
    from deepfisik.data.graphs import GraphConfig
    from deepfisik.models.regression import RegressionGNN
    from deepfisik.models.classification import GNNOligo

    print(f"Model classes loaded: {GNNOligo.__name__}, {RegressionGNN.__name__}")
    print(f"CUDA devices visible: {torch.cuda.device_count()}. The demo runs on CPU.")
    _, _, graph = next(movie_graphs(example_path("dimer"), GraphConfig(), "dimer"))
    print(f"Example graph loaded with {len(graph['x'])} detections and {len(graph['edge_attr'])} edges.")
    print("Ready to run deepfisik demo.")
