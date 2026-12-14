"""CPU integration checks for the same seven workflows users invoke from scripts/."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
HAS_GRAPH_STACK = all(importlib.util.find_spec(name) for name in ("torch", "torch_geometric"))
TRUTH = {"AP2": .10, "AP3": .20, "AP4": .30, "DR2": 1.0, "DR3": 2.0,
         "DR4": 3.0, "RD": 6.0, "LF": .45, "DC": .08}
KINETICS = {"dimer": ["AP2", "DR2"], "trimer": ["AP2", "AP3", "DR2", "DR3"],
            "tetramer": ["AP2", "AP3", "AP4", "DR2", "DR3", "DR4"]}


@unittest.skipUnless(HAS_GRAPH_STACK, "CPU PyTorch and PyTorch Geometric are required")
class PublicWorkflowTests(unittest.TestCase):
    def exercise(self, state, dc=False):
        import torch
        from torch_geometric.data import Data
        classifier = state == "classification"
        name = state if classifier else state + "s"
        variant = [] if classifier else ["--with-dc" if dc else "--no-dc"]
        targets = [] if classifier else KINETICS[state] + ["RD", "LF"] + (["DC"] if dc else [])
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

        def run(command, *args):
            result = subprocess.run([sys.executable, str(REPO / "scripts" / f"{command}_{name}.py"),
                                     *variant, *map(str, args)], env=env, cwd=REPO, capture_output=True,
                                    text=True, timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_dir = root / "run"
            run("train", "--out", run_dir)  # Same data and settings as the bare command.
            checkpoint = run_dir / "best_checkpoint.pt"
            diagnostics = run_dir / ("classification_diagnostics.npz" if classifier else "regression_diagnostics.npz")
            test = pd.read_csv(run_dir / "test_predictions.csv")
            self.assertIn("ood_p", test)
            self.assertTrue((run_dir / "training_history.csv").is_file())
            # The demo datasets have four edge features. Match the actual checkpoint if that changes.
            params = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_params"]
            edges = int(params["model_edge_dim"][0])
            data = Data(x=torch.tensor([[0., 0., .2], [1., 0., .6], [0., 1., .8], [1., 1., .4]]),
                        edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]),
                        edge_attr=torch.arange(4 * edges, dtype=torch.float32).reshape(4, edges) / 10)
            processed = root / "external" / "processed"
            processed.mkdir(parents=True)
            torch.save(data, processed / "data_test_0.pt")
            if classifier:
                data.oligoLabel = torch.tensor([1])
            for target in targets:
                setattr(data, target, torch.tensor([TRUTH[target]]))
            torch.save(data, processed / "data_0.pt")
            common = ["--data-root", processed.parent, "--checkpoint", checkpoint,
                      "--diagnostics", diagnostics, "--device", "cpu"]
            run("predict", *common, "--out", root / "labeled", "--labels")
            run("predict", *common, "--out", root / "unlabeled", "--test-files")
            labeled, unlabeled = (pd.read_csv(root / mode / "input_predictions.csv")
                                  for mode in ("labeled", "unlabeled"))
            self.assertTrue(0 < unlabeled.ood_p.item() <= 1)
            self.assertEqual(labeled.latent_support.item(), unlabeled.latent_support.item())
            if classifier:
                cols = ["probability_" + name for name in ("monomers", "dimers", "trimers", "tetramers")]
                self.assertAlmostEqual(unlabeled[cols].to_numpy().sum(), 1.)
                np.testing.assert_allclose(labeled[cols], unlabeled[cols])
                self.assertIn("prediction_set", unlabeled)
                self.assertEqual(labeled.true_class.item(), 1)
                self.assertNotIn("true_class", unlabeled)
            else:
                self.assertEqual([c for c in unlabeled if c.endswith("_lower")],
                                 [t + "_lower" for t in targets])
                self.assertFalse(any(c.endswith("_true") for c in unlabeled))
                for target in targets:
                    self.assertAlmostEqual(labeled[target + "_true"].item(), TRUTH[target])
                    bounds = [target + suffix for suffix in ("_lower", "_prediction", "_upper")]
                    row = unlabeled[bounds].to_numpy()[0]
                    self.assertTrue(np.isfinite(row).all() and row[0] <= row[1] <= row[2])
                    np.testing.assert_allclose(labeled[bounds], unlabeled[bounds])

    def test_classifier(self):
        self.exercise("classification")

    def test_dimer(self):
        self.exercise("dimer")

    def test_dimer_dc(self):
        self.exercise("dimer", True)

    def test_trimer(self):
        self.exercise("trimer")

    def test_trimer_dc(self):
        self.exercise("trimer", True)

    def test_tetramer(self):
        self.exercise("tetramer")

    def test_tetramer_dc(self):
        self.exercise("tetramer", True)
