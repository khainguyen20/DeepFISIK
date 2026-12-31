"""Training-only replay, with tiny temporary examples in both graph formats."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "torch_geometric"))


@unittest.skipUnless(AVAILABLE, "PyTorch and PyTorch Geometric are required")
class MixedTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch_geometric.data import Data
        from deepfisik.data import replay as mix
        from deepfisik.commands import regression as api
        from deepfisik.data.processed import SMI

        self.mix, self.api = mix, api
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        old, new = self.root / "old", self.root / "new"
        for path in (old, new):
            (path / "processed").mkdir(parents=True)
            (path / "graph_summary").mkdir()
            (path / "graph_summary/preprocessing.json").write_text('{}')
        labels = self.root / "labels.csv"
        labels.write_text("dataset_index,group_id,AP,DR,RD,LF,DC\n" + "".join(
            f"{i},{i//2},0.15,0.3,5.0,0.4,0.1\n" for i in range(40)))
        self.labels = labels
        (new / "finish.done").touch()
        (new / "run.json").write_text(json.dumps(dict(size=2, oligomer="dimer", simulations=21)))
        # A filtered-out parent, two crops per remaining parent, unordered mapping.
        self.mapping = new / "simulation_id_mapping.csv"
        self.mapping.write_text("movie_id,source_id\n" + "".join(
            f"{i},{i//2 + 1}\n" for i in reversed(range(40))))
        for i in range(40):
            fields = dict(x=torch.tensor([[0., 1., .5], [1., 0., .9], [2., 2., .01*i]]),
                          edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
                          edge_attr=torch.eye(4))
            torch.save(fields, old / f"processed/data_{i}.pt")
            graph = Data(**fields, AP2=.2, DR2=.6, RD=3., LF=.02 + .001*(i//2),
                         DC=.1, oligoLabel=1)
            torch.save(graph, new / f"processed/data_{i}.pt")
        groups = [str(i//2) for i in range(40)]
        self.source = dict(dataset_root=str(old), dataset_length=40, groups=groups,
                           dataset_files=SMI(old).file_manifest(),
                           splits=mix.make_splits(40, 50, groups))
        self.split_file = self.root / "splits.json"
        self.split_file.write_text(json.dumps(self.source))
        self.transform = api.GraphTransform()
        self.meta = dict(transform=self.transform.config(), dataset_root=str(old),
                         splits_sha256=mix.checkpoint_digest(self.split_file))
        self.checkpoint = self.root / "original.pt"
        self.common = ["--data-root", str(new), "--device", "cpu", "--batch-size", "8",
                       "--k", "2", "--local-k", "2", "--alpha", ".25"]
        self.run = self.root / "run"
        self.args = api.build_parser().parse_args(["finetune", *self.common,
            "--checkpoint", str(self.checkpoint), "--out", str(self.run), "--epochs", "1",
            "--replay-fraction", "0.20", "--replay-labels", str(labels)])
        self.new = api.make_dataset(self.args, self.transform)

    def prepare(self):
        return self.mix.prepare_replay(self.new, self.transform, self.args, self.meta)

    def test_grouping_selection_and_mixed_batches(self):
        import torch
        from torch_geometric.data import Batch
        ds, groups, splits, info = self.prepare()
        self.assertEqual(groups[:4], ["new:1", "new:1", "new:2", "new:2"])
        self.assertEqual(len(splits["train"]), 40)
        self.assertEqual(len(set(groups[40:])), 8)
        self.assertTrue(set(ds.selected) <= set(self.source["splits"]["train"]))
        for name in ("validation", "calibration", "test"):
            self.assertLess(max(splits[name]), 40)
        for order in ([0, 40], [40, 0]):
            batch = Batch.from_data_list([ds[i] for i in order])
            self.assertFalse(hasattr(batch, "DC") or hasattr(batch, "oligoLabel"))
            targets = self.mix.physical_targets(batch, "cpu")
            torch.testing.assert_close(targets[order.index(40)], torch.tensor([.15, .3, 5., .4]))
            torch.testing.assert_close(targets[order.index(0)], torch.tensor([.2, .6, 3., .02]))
            torch.testing.assert_close(batch.edge_attr, torch.eye(4).repeat(2, 1))
        self.assertEqual(info, self.prepare()[3])
        for fraction in (0, .10):
            self.args.replay_fraction = fraction
            control, _, other, _ = self.prepare()
            if fraction:
                self.assertEqual(control.selected, ds.selected[:len(control.selected)])
            else:
                self.assertIs(control, self.new)
            self.assertEqual(other, {k: [i for i in v if i < len(control)] for k, v in splits.items()})

    def test_rejects_holdout_and_wrong_source(self):
        ds, groups, splits, info = self.prepare()
        info["source_indices"][0] = self.source["splits"]["test"][0]
        with self.assertRaisesRegex(ValueError, "outside"):
            self.mix.restore_replay(self.new, self.transform, dict(replay=info, groups=groups, splits=splits))
        self.split_file.write_text(self.split_file.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "source checkpoint"):
            self.prepare()

    def test_guards(self):
        for fraction in (-.1, 1, float("nan"), .9):
            with self.assertRaises(ValueError):
                self.mix.choose_replay(["1", "1"], [0, 1], 10, fraction, 50)
        _, groups, splits, info = self.prepare()
        original = self.labels.read_bytes()
        self.labels.write_text("changed")
        with self.assertRaisesRegex(ValueError, "label table"):
            self.mix.restore_replay(self.new, self.transform, dict(replay=info, groups=groups, splits=splits))
        self.labels.write_bytes(original)
        self.mapping.write_text("movie_id,source_id\n0,1\n0,2\n")
        with self.assertRaisesRegex(ValueError, "Invalid movie"):
            self.prepare()
        (Path(self.new.root) / "graph_summary/preprocessing.json").write_text('{"new":1}')
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            self.prepare()

    def test_tiny_finetune_and_recalibrate(self):
        import torch
        from deepfisik.models.regression import RegressionGNN
        params = dict(node_model_embedding_size=[12], edge_model_embedding_size=[12],
                      model_attention_head_dimension=[12], model_attention_heads=[3],
                      model_layers=[1], model_attention_dropout_rate=[0.], model_layer_dropout_rate=[0.],
                      model_edge_dim=[4], model_feature_size=[3], model_batch_size=[8])
        torch.save(dict(model_state_dict=RegressionGNN(params).state_dict(), model_params=params,
                        time_step=.1, run_metadata=self.meta), self.checkpoint)
        self.api.train_command(self.args, torch.device("cpu"))
        manifest = json.loads((self.run / "splits.json").read_text())
        self.assertEqual(len(manifest["replay"]["source_indices"]), 8)
        out = self.root / "calibrated"
        args = self.api.build_parser().parse_args(["calibrate", *self.common, "--out", str(out),
            "--checkpoint", str(self.run / "best_checkpoint.pt"), "--splits", str(self.run / "splits.json")])
        self.api.calibrate_command(args, torch.device("cpu"))
        self.assertEqual(manifest, json.loads((out / "splits.json").read_text()))
        self.assertTrue((out / "regression_diagnostics.npz").is_file())


    def test_units_and_checkpoint_identity(self):
        import torch
        from deepfisik.inference.regression import encode_targets, decode_predictions
        from deepfisik.data.regression_schema import RegressionSpec
        SPEC = RegressionSpec()
        y = torch.tensor([[.2, .3, 1., .05]])
        encoded = encode_targets(y, .1, SPEC)
        torch.testing.assert_close(encoded, torch.tensor([[10., .6, 1., 1.]]))
        torch.testing.assert_close(decode_predictions(encoded, .1, SPEC), y)
        self.assertEqual(encode_targets(y, .1)[0, -1].item(), 1.)
        state = {head + "." + part: None for head in SPEC.head_names for part in ("bias", "weight")}
        with self.assertRaisesRegex(ValueError, "LF x20"):
            SPEC.validate_checkpoint(dict(model_state_dict=state, target_encoding=SPEC.encoding.replace("LFx20", "LFx10")))
        with self.assertRaisesRegex(ValueError, "LF x20"):
            SPEC.validate_checkpoint(dict(model_state_dict=state,
                                          run_metadata=dict(target_encoding=SPEC.encoding.replace("LFx20", "LFx10"))))
