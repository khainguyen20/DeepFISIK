"""Exercise all commands without a GPU or project datasets."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from deepfisik.original import cli
from deepfisik.original.dataset import OligomerDataset, verify_movies
from deepfisik.original.graphs import GraphConfig


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cache = self.base / "cache"
        self.sources, self.roots = [], []
        for c, name in enumerate(("monomer", "dimer", "trimer", "tetramer")):
            d = self.base / name
            (d / "raw").mkdir(parents=True)
            self.roots.extend([f"--{name}-root", d])
            self.sources.append(dict(root=str(d), class_index=c))
            for i in range(10):
                (d / "raw" / f"graph_{i}.csv").write_text(
                    "Frame,X,Y,Intensity,DC\n0,1,1,1,0\n0,2,3,3,0\n1,3,0,2,0\n" f"1,1,1,{4+i*.05},0\n"
                )

    def command(self, *args):
        with patch.object(sys, "argv", ["scriptPredictOligo.py", *map(str, args)]):
            cli.main()

    def test_cache_and_identical_preprocessing(self):
        d = OligomerDataset(self.sources, GraphConfig(), cache_dir=self.cache)
        for i in (0, 10, 20, 30):
            g = d[i]
            self.assertEqual(g.oligoLabel.item(), i // 10)
            self.assertIsNone(getattr(g, "DC", None))
            self.assertTrue(torch.equal(g.x, d[0].x))
            self.assertTrue(torch.equal(g.edge_attr, d[0].edge_attr))
            self.assertTrue(torch.equal(g.edge_index, d[0].edge_index))
        other_scale = OligomerDataset(self.sources, GraphConfig(imean=0.01), cache_dir=self.cache)
        self.assertNotEqual(d.records[0][2], other_scale.records[0][2])
        altered = OligomerDataset(self.sources, GraphConfig(radius_um=0.1), cache_dir=self.cache)
        self.assertNotEqual(d.records[0][2], altered.records[0][2])
        self.assertLess(altered[0].num_edges, d[0].num_edges)
        Path(d.sample_id(0)).write_text("Frame,X,Y,Intensity\n0,0,0,9\n1,1,1,9\n")
        changed = OligomerDataset(self.sources, GraphConfig(), cache_dir=self.cache)
        self.assertNotEqual(d.records[0][2], changed.records[0][2])
        with self.assertRaises(ValueError):
            verify_movies(changed, d.manifest)

    def test_normalize_xy_after_loading(self):
        raw = OligomerDataset(self.sources, GraphConfig(), cache_dir=self.cache)
        config = GraphConfig(normalize_xy=True)
        scaled = OligomerDataset(self.sources, config, cache_dir=self.cache)
        self.assertEqual(raw.records, scaled.records)
        self.assertEqual(raw.config.metadata(), config.graph_metadata())
        self.assertNotEqual(raw.config.metadata(), config.metadata())
        graph = scaled[0]  # cache miss
        original = raw[0]  # cache hit must still have pixel coordinates
        expected = torch.tensor([[0, 1/3], [0.5, 1], [1, 0], [0, 1/3]])
        torch.testing.assert_close(graph.x[:, :2], expected)
        self.assertEqual(original.x[:, :2].max().item(), 3)
        self.assertTrue(torch.equal(scaled[0].x, graph.x))
        self.assertTrue(torch.equal(graph.x[:, 2], original.x[:, 2]))
        self.assertTrue(torch.equal(graph.edge_index, original.edge_index))
        self.assertTrue(torch.equal(graph.edge_attr, original.edge_attr))
        Path(raw.sample_id(1)).write_text("Frame,X,Y,Intensity\n0,5,8,1\n1,5,-3,2\n")
        flat = OligomerDataset(self.sources, config)[1]
        torch.testing.assert_close(flat.x[:, :2], torch.tensor([[0., 1.], [0., 0.]]))

    def test_first_available_per_class(self):
        for source in self.sources:
            root = Path(source["root"])
            folder = root / "processed"
            folder.mkdir()
            for movie in (101, 11, 2, 10, 4):
                (folder / f"data_{movie}.pt").touch()
        dataset = OligomerDataset(self.sources, GraphConfig(), limit=3, processed=True)
        expected = [(movie, label) for label in range(4) for movie in (2, 4, 10)]
        self.assertEqual([(int(p.stem[5:]), label) for p, label, _ in dataset.records], expected)
        raw = OligomerDataset(self.sources, GraphConfig(), limit=3)
        self.assertEqual([p.name for p, _, _ in raw.records],
                         ["graph_0.csv", "graph_1.csv", "graph_2.csv"] * 4)

    def test_previous_split_order(self):
        from types import SimpleNamespace

        path = self.base / "splits.json"
        args = SimpleNamespace(splits=path, cache_dir=None)
        path.write_text("{}")  # Older manifests did not record the file order.
        with patch.object(cli, "data_sources", return_value=self.sources):
            old = cli.make_dataset(args, GraphConfig(), limit=3)
            path.write_text('{"file_order": "numeric"}')
            current = cli.make_dataset(args, GraphConfig(), limit=3)
        expected = np.random.default_rng(42).permutation(10)[:3]
        self.assertEqual([p.name for p, _, _ in old.records],
                         [f"graph_{i}.csv" for i in expected] * 4)
        self.assertEqual([p.name for p, _, _ in current.records],
                         ["graph_0.csv", "graph_1.csv", "graph_2.csv"] * 4)

    def test_legacy_order_check(self):
        d = OligomerDataset(self.sources, GraphConfig(), limit=10)
        old = json.loads(json.dumps(d.manifest))
        for source in old:
            for record in source["files"]:
                record["file_name"] = (
                    record["file_name"].replace("graph_", "data_").replace(".csv", ".pt")
                )
        verify_movies(d, old, legacy=True)
        old[1]["files"].reverse()
        with self.assertRaisesRegex(ValueError, "Movie IDs"):
            verify_movies(d, old, legacy=True)

    def test_prepare_train_calibrate_predict(self):
        self.run_workflow(False)

    def test_prepare_train_calibrate_predict_normalized(self):
        self.run_workflow(True)

    def run_workflow(self, normalize_xy):
        work = self.base / "prepared"
        self.command("prepare", "--link-processed", *self.roots, "--out", work, "--cache-dir", self.cache)
        with (work / "graph_summary.csv").open() as f:
            summary = list(csv.DictReader(f))
        self.assertEqual(len(summary), 40)
        config = GraphConfig(normalize_xy=normalize_xy)
        graphs = OligomerDataset(self.sources, config, processed=True)
        self.assertEqual(graphs[0].x[:, :2].max().item(), 1 if normalize_xy else 3)
        self.assertEqual(graphs[0].edge_attr.shape, (4, 4))
        edges = graphs[0].edge_attr
        expected = (edges[:, 2] < 0.001).float().mean()
        self.assertAlmostEqual(float(summary[0]["near_zero_similarity"]), expected.item())
        for row in summary:
            raw = Path(row["sample_id"])
            dest = raw.parent.parent / "processed" / ("data_" + raw.stem[6:] + ".pt")
            self.assertTrue(dest.samefile(row["cache_path"]))
        run = self.base / "run"
        self.command(
            "train",
            *(["--normalize-xy"] if normalize_xy else []),
            *self.roots,
            "--cache-dir",
            self.cache,
            "--out",
            run,
            "--device",
            "cpu",
            "--epochs",
            1,
            "--layers",
            1,
            "--embedding-dim",
            12,
            "--heads",
            3,
            "--batch-size",
            8,
            "--k",
            2,
        )
        self.assertTrue((run / "test_confusion.csv").is_file())
        params = json.loads((run / "model_params.json").read_text())
        self.assertEqual(params["model_edge_dim"], [4])
        checkpoint = run / "best_checkpoint.pt"
        self.assertEqual(json.loads((run / "preprocessing.json").read_text()), config.metadata())
        saved = torch.load(checkpoint, weights_only=True)["run_metadata"]["transform"]
        self.assertEqual(GraphConfig(**saved["settings"]), config)
        cal = self.base / "cal"
        self.command(
            "calibrate",
            *self.roots,
            "--cache-dir",
            self.cache,
            "--out",
            cal,
            "--checkpoint",
            checkpoint,
            "--splits",
            run / "splits.json",
            "--k",
            2,
            "--device",
            "cpu",
        )
        pred = self.base / "pred"
        exp = self.base / "independent"
        (exp / "raw").mkdir(parents=True)
        for i in range(2):
            values = np.array([[0, 1, 1, 1], [0, 2, 3, 3], [1, 3, 0, 2], [1, 1, 1, 5]], dtype=float)
            values[:, 3] *= 0.0022
            np.savetxt(
                exp / "raw" / f"graph_{i}.csv",
                values,
                delimiter=",",
                header="Frame,X,Y,Intensity",
                comments="",
            )
        flags = [
            "--checkpoint",
            checkpoint,
            "--diagnostics",
            cal / "classification_diagnostics.npz",
            "--device",
            "cpu",
        ]
        self.command("predict", "--data-root", exp, "--out", pred, *flags)
        with (pred / "input_predictions.csv").open() as f:
            a, b = csv.DictReader(f)
        self.assertNotIn("true_class", a)
        self.assertIn("ood_p", a)
        cols = ["probability_" + name for name in cli.CLASS_NAMES]
        self.assertAlmostEqual(sum(float(a[c]) for c in cols), 1)
        for c in cols:
            self.assertAlmostEqual(float(a[c]), float(b[c]), places=6)
        with self.assertRaisesRegex(ValueError, "fitting/calibration"):
            self.command(
                "predict", "--data-root", self.sources[0]["root"], "--out", self.base / "bad", *flags
            )
        state = torch.load(checkpoint, weights_only=True)
        state["run_metadata"]["transform"]["version"] = "movie_affine_v1"
        torch.save(state, checkpoint)
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            self.command("predict", "--data-root", exp, "--out", self.base / "bad", *flags)
