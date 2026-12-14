"""Synthetic CPU workflow checks, not scientific performance benchmarks."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

AVAILABLE = (importlib.util.find_spec("torch") is not None
             and importlib.util.find_spec("torch_geometric") is not None)


@unittest.skipUnless(AVAILABLE, "PyTorch and PyTorch Geometric are required")
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch_geometric.data import Data
        self.torch = torch
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.processed = self.root / "processed"
        self.processed.mkdir()
        self.graph = Data(
            x=torch.tensor([[0., 0., .5], [2., 0., 1.], [0., 3., 1.5], [2., 3., .8]]),
            edge_index=torch.tensor([[0, 1, 2, 3, 1, 2, 3, 0],
                                     [1, 2, 3, 0, 0, 1, 2, 3]]),
            edge_attr=torch.tensor([[.1, .2]]).repeat(8, 1))
        self.script = Path(__file__).resolve().parents[3] / "src/deepfisik/calibrated/with_dc" / "scriptPredictInteractionsDC.py"

    def run_script(self, *arguments, success=True):
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        result = subprocess.run([sys.executable, str(self.script), *map(str, arguments)],
                                env=env, capture_output=True, text=True, timeout=120)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def write_simulations(self, count=80, include_dc=True):
        for i in range(count):
            graph = self.graph.clone()
            graph.x[:, 2] *= 1 + i / 100
            setattr(graph, "AP" if i % 2 else "AP2", self.torch.tensor([.1 + i / 200]))
            setattr(graph, "DR" if i % 2 else "DR2", self.torch.tensor([.2 + i / 50]))
            graph.RD = self.torch.tensor([5. + i / 10])
            graph.LF = self.torch.tensor([.3 + i / 200])
            if include_dc:
                graph.DC = self.torch.tensor([.01 + i / 1000])
            self.torch.save(graph, self.processed / f"data_{i}.pt")

    def test_loader_transform_once_and_unlabeled_graph(self):
        from deepfisik.calibrated.common.datasetInteractionsReadAll import SMI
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
        self.assertTrue(dataset.sample_id(0).endswith("data_2.pt"))
        self.assertTrue(SMI(self.root, test=True).sample_id(0).endswith("data_test_2.pt"))

    def test_five_heads_checkpoint_roundtrip_and_old_checkpoint_rejection(self):
        from torch_geometric.data import Batch
        from deepfisik.calibrated.with_dc.newGNNModel import newGNN
        from deepfisik.calibrated.with_dc.scriptPredictInteractionsDC import load_checkpoint
        from deepfisik.calibrated.with_dc.regressionTargets import MODEL_VARIANT, TARGET_ENCODING, TARGETS
        params = {"node_model_embedding_size": [12], "edge_model_embedding_size": [12],
                  "model_attention_head_dimension": [12], "model_attention_heads": [3],
                  "model_layers": [1], "model_attention_dropout_rate": [0.],
                  "model_layer_dropout_rate": [0.], "model_edge_dim": [2], "model_feature_size": [3]}
        model = newGNN(params).eval()
        graph = Batch.from_data_list([self.graph, self.graph])
        expected = model(graph.x, graph.edge_index, graph.edge_attr, graph.batch, "cpu", True)
        self.assertEqual(len(expected), 9)
        self.assertEqual(tuple(expected[8].shape), (2, 12 * 9))
        self.assertTrue((expected[7] >= 0).all())
        expected[7].sum().backward()
        self.assertGreater(model.DCOut.bias.grad.abs().sum().item(), 0.)
        checkpoint = dict(model_state_dict=model.state_dict(), model_params=params, time_step=.1,
                          model_variant=MODEL_VARIANT, target_order=list(TARGETS),
                          target_encoding=TARGET_ENCODING)
        path = self.root / "model_dc.pt"
        self.torch.save(checkpoint, path)
        args = SimpleNamespace(code_dir=[], checkpoint=path, time_step=None)
        loaded, _, _, _ = load_checkpoint(args, "cpu")
        actual = loaded(graph.x, graph.edge_index, graph.edge_attr, graph.batch, "cpu", True)
        for left, right in zip(expected, actual):
            self.torch.testing.assert_close(left, right)
        for wrong_targets in (["AP2", "DR2", "RD", "LF"], ["DC", "AP2", "DR2", "RD", "LF"]):
            checkpoint["target_order"] = wrong_targets
            self.torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "scriptPredictInteractionsDC"):
                load_checkpoint(args, "cpu")
        del checkpoint["model_variant"]
        self.torch.save(checkpoint, path)
        with self.assertRaisesRegex(ValueError, "scriptPredictInteractionsDC"):
            load_checkpoint(args, "cpu")

    def test_missing_dc_fails_before_creating_output(self):
        self.write_simulations(count=40, include_dc=False)
        run = self.root / "bad_run"
        result = self.run_script("train", "--data-root", self.root, "--out", run,
                                 "--device", "cpu", "--local-k", 2, success=False)
        self.assertIn("missing ['DC']", result.stderr)
        self.assertFalse(run.exists())

    def test_train_calibrate_unlabeled_predict_and_explain(self):
        import numpy as np
        import pandas as pd
        from deepfisik.calibrated.with_dc.regressionTargets import TARGETS
        self.write_simulations()
        for i in range(2):
            graph = self.graph.clone()
            graph.x[:, 2] *= 1.7 + i / 10
            self.torch.save(graph, self.processed / f"data_test_{i}.pt")
        run = self.root / "nested" / "run"
        self.run_script("train", "--data-root", self.root, "--out", run, "--device", "cpu",
                        "--epochs", 2, "--layers", 1, "--embedding-dim", 12, "--heads", 3,
                        "--batch-size", 8, "--k", 2, "--local-k", 2, "--alpha", .2)
        manifest = json.loads((run / "splits.json").read_text())
        self.assertEqual([len(v) for v in manifest["splits"].values()], [64, 4, 8, 4])
        self.assertFalse(any("data_test_" in row["file_name"] for row in manifest["dataset_files"]))
        history = pd.read_csv(run / "training_history.csv")
        self.assertEqual(len(history), 2)
        for column in ("train_DC_mse_scaled", "validation_DC_mse_scaled"):
            self.assertTrue(np.isfinite(history[column]).all())
        metrics = pd.read_csv(run / "test_metrics.csv")
        self.assertEqual(set(metrics.parameter), set(TARGETS))
        test = pd.read_csv(run / "test_predictions.csv")
        self.assertTrue(np.isfinite(test[["DC_prediction", "DC_lower", "DC_upper", "DC_true"]]).all().all())
        self.assertTrue((test.DC_prediction >= 0).all())
        settings = json.loads((run / "diagnostic_settings.json").read_text())
        self.assertEqual(settings["calibration_n"], 8)
        self.assertEqual(settings["target_order"], list(TARGETS))

        checkpoint = run / "best_checkpoint.pt"
        self.run_script("predict", "--data-root", self.root, "--test-files",
                        "--checkpoint", checkpoint, "--diagnostics", run / "regression_diagnostics.npz",
                        "--out", self.root / "predictions", "--device", "cpu", "--batch-size", 2)
        pred = pd.read_csv(self.root / "predictions" / "input_predictions.csv")
        self.assertEqual(len(pred), 2)
        self.assertIn("ood_p", pred)
        for target in TARGETS:
            for suffix in ("prediction", "lower", "upper"):
                self.assertIn(f"{target}_{suffix}", pred)
            self.assertNotIn(f"{target}_true", pred)
        self.assertTrue(pred.sample_id.str.contains("data_test_").all())

        self.run_script("calibrate", "--data-root", self.root, "--checkpoint", checkpoint,
                        "--splits", run / "splits.json", "--out", self.root / "recalibration",
                        "--device", "cpu", "--batch-size", 8, "--k", 2, "--local-k", 2, "--alpha", .2)
        recalibrated = pd.read_csv(self.root / "recalibration" / "test_predictions.csv")
        np.testing.assert_allclose(test[["DC_prediction", "DC_lower", "DC_upper"]],
                                   recalibrated[["DC_prediction", "DC_lower", "DC_upper"]], rtol=1e-5)
        self.run_script("explain", "--data-root", self.root, "--test-files", "--checkpoint", checkpoint,
                        "--out", self.root / "explanation", "--device", "cpu", "--graph-index", 0,
                        "--steps", 8)
        completeness = pd.read_csv(self.root / "explanation" / "attribution_completeness.csv")
        self.assertEqual(completeness.parameter.tolist(), list(TARGETS))
        self.assertTrue(np.isfinite(completeness.completeness_residual).all())

    def test_finetune_inherits_source_and_recalibrates_on_new_constant_dc_data(self):
        import numpy as np
        import pandas as pd
        from deepfisik.calibrated.with_dc.regressionWorkflow import checkpoint_digest
        self.write_simulations()
        old_run = self.root / "old_run"
        self.run_script("train", "--data-root", self.root, "--out", old_run, "--device", "cpu",
                        "--epochs", 1, "--layers", 1, "--embedding-dim", 12, "--heads", 3,
                        "--batch-size", 8, "--k", 2, "--local-k", 2, "--alpha", .2)
        old_checkpoint = old_run / "best_checkpoint.pt"
        old_digest = checkpoint_digest(old_checkpoint)
        new_root = self.root / "new_data"
        self.processed = new_root / "processed"
        self.processed.mkdir(parents=True)
        for i in range(80):
            graph = self.graph.clone()
            graph.x[:, 2] *= 1.1 + i / 110
            graph.AP = self.torch.tensor([.05 + i / 500])
            graph.DR = self.torch.tensor([.1 + i / 50])
            graph.RD = self.torch.tensor([1. + i / 10])
            graph.LF = self.torch.tensor([.01 + i / 200])
            graph.DC = self.torch.tensor([.02])
            self.torch.save(graph, self.processed / f"data_{i}.pt")
        fine_run = self.root / "fine_run"
        self.run_script("finetune", "--data-root", new_root, "--checkpoint", old_checkpoint,
                        "--out", fine_run, "--device", "cpu", "--batch-size", 8,
                        "--epochs", 2, "--learning-rate", 1e-5,
                        "--k", 2, "--local-k", 2, "--alpha", .2)
        self.assertEqual(checkpoint_digest(old_checkpoint), old_digest)
        settings = json.loads((fine_run / "training_settings.json").read_text())
        self.assertEqual(settings["initialization"]["checkpoint_sha256"], old_digest)
        self.assertEqual(settings["optimizer_state"], "fresh")
        self.assertEqual(settings["time_step"], .1)
        saved = self.torch.load(fine_run / "best_checkpoint.pt", weights_only=True)
        self.assertEqual(saved["model_params"]["node_model_embedding_size"], [12])
        self.assertEqual(saved["model_params"]["model_attention_heads"], [3])
        initial = json.loads((fine_run / "initial_validation_metrics.json").read_text())
        self.assertLessEqual(saved["validation_loss"], initial["validation_loss"])
        history = pd.read_csv(fine_run / "training_history.csv")
        self.assertEqual(history.learning_rate.iloc[0], 1e-5)
        prediction = pd.read_csv(fine_run / "test_predictions.csv")
        self.assertTrue(prediction.sample_id.str.startswith(str(new_root)).all())
        np.testing.assert_allclose(prediction.DC_true, .02)
        self.assertTrue(np.isfinite(prediction[["DC_prediction", "DC_lower", "DC_upper"]]).all().all())
        self.assertEqual(prediction.diagnostics_sha256.nunique(), 1)
        self.assertEqual(prediction.diagnostics_sha256.iloc[0],
                         checkpoint_digest(fine_run / "regression_diagnostics.npz"))

        rejected = self.root / "bad_fine_run"
        result = self.run_script("finetune", "--data-root", new_root, "--checkpoint", old_checkpoint,
                                 "--out", rejected, "--time-step", .2, success=False)
        self.assertIn("time-step", result.stderr)
        self.assertFalse(rejected.exists())


if __name__ == "__main__":
    unittest.main()
