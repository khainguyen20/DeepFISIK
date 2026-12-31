"""Real PyTorch/PyG tests using the supplied encoder/decoder modules.

Includes a small synthetic end-to-end run, not a scientific performance test.
Explicitly skipped when the environment lacks torch or torch_geometric.
"""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from deepfisik.data.regression_schema import RegressionSpec

SPEC = RegressionSpec("dimer")

AVAILABLE = (importlib.util.find_spec("torch") is not None
             and importlib.util.find_spec("torch_geometric") is not None)


@unittest.skipUnless(AVAILABLE, "PyTorch and PyTorch Geometric are required")
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch_geometric.data import Data
        self.torch = torch
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.processed = self.root / "processed"
        self.processed.mkdir()
        self.graph = Data(x=torch.tensor([[0., 0., .5], [2., 0., 1.],
                                          [0., 3., 1.5], [2., 3., .8]]),
                          edge_index=torch.tensor([[0, 1, 2, 3, 1, 2, 3, 0],
                                                   [1, 2, 3, 0, 0, 1, 2, 3]]),
                          edge_attr=torch.tensor([[.1, .2]]).repeat(8, 1))

    def test_loader_transform_once_and_unlabeled_graph(self):
        from deepfisik.data.processed import SMI
        self.torch.save(self.graph, self.processed / "data_2.pt")
        self.torch.save(self.graph, self.processed / "data_test_2.pt")
        calls = []
        def transform(data):
            calls.append(1)
            data.x = data.x + 1
            return data
        dataset = SMI(self.root, transform=transform)
        self.assertEqual(len(dataset), 1)
        graph = dataset[0]
        self.assertEqual(len(calls), 1)
        self.torch.testing.assert_close(graph.x, self.graph.x + 1)
        self.assertIsNone(getattr(graph, "DC", None))
        self.assertIsNone(getattr(graph, "AP2", None))
        self.assertTrue(dataset.sample_id(0).endswith("data_2.pt"))
        self.assertTrue(SMI(self.root, test=True).sample_id(0).endswith("data_test_2.pt"))

    def test_four_heads_and_rejecting_extra_outputs(self):
        from torch_geometric.data import Batch
        from deepfisik.models.regression import RegressionGNN
        from deepfisik.commands.regression import load_checkpoint
        params = {"node_model_embedding_size": [12], "edge_model_embedding_size": [12],
                  "model_attention_head_dimension": [12], "model_attention_heads": [3],
                  "model_layers": [1], "model_attention_dropout_rate": [0.],
                  "model_layer_dropout_rate": [0.], "model_edge_dim": [2], "model_feature_size": [3]}
        model = RegressionGNN(params, SPEC).eval()
        graph = Batch.from_data_list([self.graph])
        expected = model(graph.x, graph.edge_index, graph.edge_attr, graph.batch, "cpu", True)
        self.assertEqual(len(expected), 8)
        self.assertEqual(tuple(expected[7].shape), (1, 12 * 9))
        self.assertFalse(any("DCOut" in key for key in model.state_dict()))
        state = dict(model.state_dict())
        path = self.root / "weights.pt"
        self.torch.save(dict(model_state_dict=state, model_params=params, time_step=.1), path)
        args = SimpleNamespace(state="dimer", command="predict", labels=False,
                               checkpoint=path, time_step=None)
        loaded, _, _, _ = load_checkpoint(args, "cpu")
        state.update({"DCOut.weight": self.torch.zeros(1, 3), "DCOut.bias": self.torch.zeros(1)})
        self.torch.save(dict(model_state_dict=state, model_params=params, time_step=.1), path)
        with self.assertRaisesRegex(ValueError, "dimer checkpoint"):
            load_checkpoint(args, "cpu")
        actual = loaded(graph.x, graph.edge_index, graph.edge_attr, graph.batch, "cpu", True)
        for left, right in zip(expected, actual):
            self.torch.testing.assert_close(left, right)

    def test_synthetic_train_calibrate_and_unlabeled_predict(self):
        import pandas as pd
        for i in range(40):
            graph = self.graph.clone()
            graph.x[:, 2] *= 1 + i / 100
            graph.AP2 = self.torch.tensor([.1 + i / 100])
            graph.DR2 = self.torch.tensor([.2 + i / 50])
            graph.RD = self.torch.tensor([5. + i / 10])
            graph.LF = self.torch.tensor([.3 + i / 100])
            self.torch.save(graph, self.processed / f"data_{i}.pt")
        # Same root, independent test-prefix files, no labels (including no DC).
        for i in range(2):
            graph = self.graph.clone()
            graph.x[:, 2] *= 1.7 + i / 10
            self.torch.save(graph, self.processed / f"data_test_{i}.pt")
        run = self.root / "run"
        common = [sys.executable, "-m", "deepfisik", "regression"]
        result = subprocess.run(common + ["train", "--data-root", str(self.root), "--out", str(run),
            "--device", "cpu", "--epochs", "1", "--layers", "1", "--embedding-dim", "12",
            "--heads", "3", "--batch-size", "8", "--k", "2", "--local-k", "2", "--alpha", ".2"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        manifest = json.loads((run / "splits.json").read_text())
        self.assertEqual(manifest["dataset_length"], 40)
        self.assertFalse(any("data_test_" in row["file_name"] for row in manifest["dataset_files"]))
        result = subprocess.run(common + ["predict", "--data-root", str(self.root), "--test-files",
            "--checkpoint", str(run / "best_checkpoint.pt"), "--diagnostics",
            str(run / "regression_diagnostics.npz"), "--out", str(self.root / "predictions"),
            "--device", "cpu", "--batch-size", "2"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        pred = pd.read_csv(self.root / "predictions" / "input_predictions.csv")
        self.assertEqual(len(pred), 2)
        self.assertIn("ood_p", pred.columns)
        self.assertIn("AP2_lower", pred.columns)
        self.assertNotIn("DC_prediction", pred.columns)
        self.assertTrue(pred.sample_id.str.contains("data_test_").all())


if __name__ == "__main__":
    unittest.main()
