"""Real classifier integration checks; skipped without PyTorch/PyG."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

AVAILABLE = (importlib.util.find_spec("torch") is not None
             and importlib.util.find_spec("torch_geometric") is not None)


@unittest.skipUnless(AVAILABLE, "PyTorch and PyTorch Geometric are required")
class ClassificationIntegrationTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch_geometric.data import Data
        self.torch = torch
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.graph = Data(x=torch.tensor([[0., 0., .5], [2., 0., 1.], [0., 3., 1.5], [2., 3., .8]]),
                          edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]),
                          edge_attr=torch.tensor([[.1, .2]]).repeat(4, 1))

    def test_mixed_class_metadata_and_onehot_labels(self):
        from torch_geometric.data import Batch
        from deepfisik.calibrated.standard.classificationWorkflow import ClassificationTransform
        graphs = []
        for i in range(4):
            graph = self.graph.clone()
            for stage in range(2, max(2, i + 1) + 1):
                graph[f"AP{stage}"] = self.torch.tensor([stage / 10])
                graph[f"DR{stage}"] = self.torch.tensor([stage * 2.])
            graph.DC = self.torch.tensor([.1])
            graph.oligoLabel = self.torch.eye(4)[i:i+1]
            graphs.append(ClassificationTransform()(graph))
        batch = Batch.from_data_list(graphs)
        self.assertEqual(batch.oligoLabel.tolist(), [0, 1, 2, 3])
        for name in ("AP2", "AP3", "AP4", "DR2", "DR3", "DR4", "DC"):
            self.assertIsNone(getattr(batch, name, None))
        self.assertIsNone(getattr(ClassificationTransform()(self.graph), "oligoLabel", None))

    def test_loss_uses_raw_logits(self):
        from deepfisik.calibrated.standard.customLossOligo import OligoClassificationLoss
        logits = self.torch.tensor([[10., 0., 0., 0.], [0., 0., 0., 10.]], requires_grad=True)
        labels = self.torch.tensor([0, 3])
        loss = OligoClassificationLoss()(logits, labels)
        self.assertLess(loss.item(), .001)
        loss.backward()
        self.assertTrue(self.torch.isfinite(logits.grad).all())

    def test_synthetic_classifier_training_and_unlabeled_prediction(self):
        import pandas as pd
        flags = []
        for c, name in enumerate(("monomer", "dimer", "trimer", "tetramer")):
            root = self.root / name
            processed = root / "processed"
            processed.mkdir(parents=True)
            for i in range(12):
                graph = self.graph.clone()
                graph.x[:, 2] *= 1 + c + i / 100
                for stage in range(2, max(2, c + 1) + 1):
                    graph[f"AP{stage}"] = self.torch.tensor([stage / 10])
                    graph[f"DR{stage}"] = self.torch.tensor([stage * 2.])
                self.torch.save(graph, processed / f"data_{i}.pt")
            flags += [f"--{name}-root", str(root)]
        run = self.root / "classification_run"
        cmd = [sys.executable, "-m", "deepfisik.calibrated", "classification", "train", *flags,
               "--out", str(run), "--device", "cpu", "--epochs", "1", "--layers", "1",
               "--samples-per-class", "10", "--split-fractions", ".6", ".1", ".2", ".1",
               "--embedding-dim", "12", "--heads", "3", "--batch-size", "8", "--k", "2"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        settings = json.loads((run / "diagnostic_settings.json").read_text())
        self.assertEqual(settings["class_names"], ["monomers", "dimers", "trimers", "tetramers"])
        self.assertEqual(settings["prediction_set_method"], "class_conditional_LAC")
        manifest = json.loads((run / "splits.json").read_text())
        self.assertEqual(len(manifest["selected_rows"]), 40)
        rerun = subprocess.run([sys.executable, "-m", "deepfisik.calibrated", "classification", "calibrate", *flags,
            "--checkpoint", str(run / "best_checkpoint.pt"), "--splits", str(run / "splits.json"),
            "--out", str(self.root / "recal"), "--k", "2", "--device", "cpu"],
            capture_output=True, text=True)
        self.assertEqual(rerun.returncode, 0, rerun.stdout + rerun.stderr)
        unknown = self.root / "experiment"
        (unknown / "processed").mkdir(parents=True)
        self.torch.save(self.graph, unknown / "processed" / "data_0.pt")
        result = subprocess.run([sys.executable, "-m", "deepfisik.calibrated", "classification", "predict",
            "--data-root", str(unknown), "--checkpoint", str(run / "best_checkpoint.pt"),
            "--diagnostics", str(run / "classification_diagnostics.npz"),
            "--out", str(self.root / "prediction"), "--device", "cpu"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        frame = pd.read_csv(self.root / "prediction" / "input_predictions.csv")
        self.assertIn("probability_dimers", frame.columns)
        self.assertIn("confidence", frame.columns)
        self.assertIn("ood_p", frame.columns)
        self.assertNotIn("true_class", frame.columns)
        self.assertAlmostEqual(frame[[f"probability_{c}" for c in settings["class_names"]]].sum(axis=1).iloc[0], 1.)


if __name__ == "__main__":
    unittest.main()
