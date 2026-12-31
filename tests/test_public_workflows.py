"""End-to-end tests of the documented public commands and portable run files."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import unittest

import numpy as np
import pandas as pd
import torch

from deepfisik.cli import main
from deepfisik.commands.prepare import example_path, prepare
from deepfisik.data.graphs import GraphConfig
from deepfisik.data.regression_schema import RegressionSpec
from deepfisik.inference.regression import encode_targets, decode_predictions


def run(*args):
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as errors:
        try:
            main([str(arg) for arg in args])
        except SystemExit as exc:
            if exc.code:
                raise ValueError(errors.getvalue()) from exc


class PublicWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.base = Path(temp.name)
        cls.demo = cls.base / "demo"
        cls.new_data = cls.demo / "graphs/unlabeled"
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        run("demo", "--out", cls.demo)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_portable_inference_with_just_two_files_on_cpu(self):
        for task in ("regression", "classification"):
            with self.subTest(task=task):
                trained = self.demo / task
                copied = self.tmp / task
                copied.mkdir()
                for filename in ("best_checkpoint.pt", f"{task}_diagnostics.npz"):
                    shutil.copyfile(trained / filename, copied / filename)
                predictions = copied / "inference"
                run(task, "predict", "--run", copied, "--data-root", self.new_data,
                    "--out", predictions, "--device", "cpu")
                frame = pd.read_csv(predictions / "input_predictions.csv")
                pd.testing.assert_frame_equal(frame, pd.read_csv(trained / "example/input_predictions.csv"))
                self.assertTrue(Path(frame.sample_id[0]).is_file())
                self.assertEqual(len(frame), 1)
                self.assertIn("review_required", frame)
                if task == "classification":
                    self.assertEqual(len(frame.filter(regex="^probability_").columns), 4)
                    np.testing.assert_allclose(frame.filter(regex="^probability_").sum(axis=1), [1.])
                    self.assertNotIn("true_class", frame)
                else:
                    self.assertNotIn("DC_prediction", frame)
                    for name in ("AP2", "DR2", "RD", "LF"):
                        self.assertLessEqual(frame[f"{name}_lower"][0], frame[f"{name}_upper"][0])

    def test_different_preprocessing_and_copied_training_tables_are_rejected(self):
        prepared = self.tmp / "new"
        prepare(example_path("unlabeled"), prepared, config=GraphConfig(pixel_size_um=.2))
        duplicate = self.tmp / "copy"
        prepare(example_path("dimer"), duplicate)
        for task in ("classification", "regression"):
            for data, reason in [(prepared, "Preprocessing mismatch"), (duplicate, "used during training")]:
                with self.subTest(task=task, reason=reason), self.assertRaisesRegex(ValueError, reason):
                    run(task, "predict", "--run", self.demo / task, "--data-root", data,
                        "--out", self.tmp / "predictions", "--device", "cpu")
        self.assertFalse((self.tmp / "predictions").exists())

    def test_demo_cannot_overwrite_a_run(self):
        with self.assertRaisesRegex(ValueError, "empty output"):
            run("demo", "--out", self.demo)

    def test_dimer_state_mismatch_and_label_checks(self):
        with self.assertRaisesRegex(ValueError, "trimer checkpoint"):
            run("regression", "predict", "--state", "trimer", "--run", self.demo / "regression",
                "--data-root", self.new_data, "--out", self.tmp)
        with self.assertRaisesRegex(ValueError, "Missing targets"):
            run("regression", "predict", "--run", self.demo / "regression", "--labels",
                "--data-root", self.new_data, "--out", self.tmp)

    def test_dimer_replay_accepts_prepared_targets_and_retains_parent_groups(self):
        original = self.demo / "regression"
        unlabeled = pd.read_csv(example_path("unlabeled"))
        rows = []
        for i in range(20):
            parent = i // 2
            rows.append(unlabeled.assign(Movie=300 + i, SourceID=70 + parent,
                                        X=unlabeled.X + i / 10, Intensity=unlabeled.Intensity * (1 + i / 100),
                                        AP2=.1 + parent / 100, DR2=.2, RD=1, LF=.03))
        table = self.tmp / "dimers.csv"
        pd.concat(rows).to_csv(table, index=False)
        data = self.tmp / "prepared"
        run("prepare", "--state", "dimer", "--input", table, "--out", data)
        mixed = self.tmp / "mixed"
        diagnostic_args = ["--device", "cpu", "--k", 2, "--local-k", 2, "--alpha", .25, "--batch-size", 4]
        run("regression", "finetune", "--data-root", data, "--out", mixed,
            "--checkpoint", original / "best_checkpoint.pt", "--replay-fraction", .2,
            "--epochs", 1, "--split-fractions", .4, .2, .3, .1, *diagnostic_args)
        source = json.loads((original / "splits.json").read_text())
        saved = json.loads((mixed / "splits.json").read_text())
        chosen = saved["replay"]["source_indices"]
        self.assertEqual(len(chosen), 2)
        self.assertTrue(set(chosen) <= set(source["splits"]["train"]))
        self.assertEqual(len(saved["splits"]["train"]), 10)
        seen = set()
        for name, indices in saved["splits"].items():
            groups = {saved["groups"][i] for i in indices}
            self.assertFalse(groups.intersection(seen))
            seen.update(groups)
            if name != "train":
                self.assertTrue(all(i < 20 for i in indices))
        recalibrated = self.tmp / "calibrated"
        run("regression", "calibrate", "--data-root", data, "--out", recalibrated,
            "--checkpoint", mixed / "best_checkpoint.pt", "--splits", mixed / "splits.json", *diagnostic_args)
        a, b = [pd.read_csv(folder / "test_predictions.csv") for folder in (mixed, recalibrated)]
        pd.testing.assert_frame_equal(a.drop(columns="diagnostics_sha256"), b.drop(columns="diagnostics_sha256"))

    def test_finetune_classifier_reuses_exact_split(self):
        for_task = self.demo / "classification"
        out = self.tmp / "adapted"
        args = ["classification", "finetune", "--data-root", self.demo / "graphs",
                "--out", out, "--checkpoint", for_task / "best_checkpoint.pt", "--epochs", 1,
                "--batch-size", 4, "--k", 2, "--alpha", .25, "--device", "cpu"]
        with self.assertRaisesRegex(ValueError, "exact --splits"):
            run(*args)
        run(*args, "--splits", for_task / "splits.json")
        before, after = [json.loads((folder / "splits.json").read_text()) for folder in (for_task, out)]
        self.assertEqual(before["splits"], after["splits"])
        self.assertTrue((out / "classification_diagnostics.npz").exists())

    def test_higher_order_train_and_predict_and_scale_targets(self):
        for state, outputs in [("dimer", 4), ("trimer", 6), ("tetramer", 8)]:
            with self.subTest(state=state):
                spec = RegressionSpec(state)
                y = torch.ones(1, outputs)
                encoded = encode_targets(y, .1, spec)
                self.assertEqual(encoded[0, -1].item(), 20 if state == "dimer" else 10)
                torch.testing.assert_close(y, decode_predictions(encoded, .1, spec))
                run_dir = self.demo / "regression" if state == "dimer" else self.tmp / state
                if state != "dimer":
                    run("regression", "train", "--state", state, "--data-root", self.demo / "graphs" / state,
                        "--out", run_dir, "--batch-size", 4, "--device", "cpu", "--epochs", 1,
                        "--layers", 1, "--embedding-dim", 12, "--heads", 3, "--k", 2, "--local-k", 2,
                        "--alpha", .25, "--split-fractions", .4, .2, .3, .1)
                    run("regression", "predict", "--state", state, "--data-root", self.new_data,
                        "--run", run_dir, "--out", run_dir / "example", "--device", "cpu")
                pred = pd.read_csv(run_dir / "example/input_predictions.csv")
                targets = [name[:-11] for name in pred if name.endswith("_prediction")
                           and name != "invalid_physical_prediction"]
                self.assertEqual(tuple(targets), spec.targets)

    def test_explain_uses_named_features_and_one_row_per_target(self):
        output = self.tmp / "explanation"
        run("regression", "explain", "--device", "cpu", "--checkpoint", self.demo / "regression/best_checkpoint.pt",
            "--data-root", self.new_data, "--graph-index", 0, "--steps", 4, "--out", output)
        values = pd.read_csv(output / "attribution_completeness.csv")
        self.assertEqual(tuple(values.parameter), RegressionSpec().targets)
        features = (output / "feature_attributions.csv").read_text()
        self.assertIn("distance_over_radius", features)
        self.assertIn("x_minmax", features)

    def test_cli_help_and_doctor(self):
        run("doctor")
        for task in ("classification", "regression"):
            for action in ("train", "finetune", "calibrate", "predict"):
                run(task, action, "--help")
            with self.assertRaisesRegex(ValueError, "unrecognized arguments"):
                run(task, "train", "--data-root", self.demo / "graphs", "--out", self.tmp, "--with-dc")


if __name__ == "__main__":
    unittest.main()
