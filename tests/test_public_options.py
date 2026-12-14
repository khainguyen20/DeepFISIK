"""Exercise public launch arguments and demo datasets without training."""
from pathlib import Path
import unittest
from unittest.mock import patch

from deepfisik import cli
from deepfisik.commands.options import classification_parser, regression_parser
from deepfisik.data.regression_schema import RegressionSpec
from deepfisik.diagnostics.regression import diagnostic_schema


def parse(workflow, argv, state):
    if workflow == "classification":
        return classification_parser().parse_args(argv)
    return regression_parser(state, workflow == "regression-dc").parse_args(argv)


class PublicOptionTests(unittest.TestCase):
    @patch.object(cli, "run", side_effect=parse)
    def test_named_regression_launchers(self, dispatch):
        for state in ("dimer", "trimer", "tetramer"):
            for dc in (False, True):
                with self.subTest(state=state, dc=dc):
                    args = getattr(cli, "train_" + state)([] if dc else ["--no-dc"])
                    self.assertEqual((args.command, args.state, args.with_dc), ("train", state, dc))
                    self.assertEqual(args.device, "cpu")
                    self.assertEqual(len(list((Path(args.data_root) / "processed").glob("data_*.pt"))), 10)
                    self.assertEqual(args.split_fractions, [.4, .2, .3, .1])
                    real = getattr(cli, "train_" + state)(["--data-root", "external", "--out", "run"])
                    self.assertEqual(tuple(real.split_fractions), (.8, .05, .10, .05))
                    self.assertEqual((real.k, real.local_k, real.alpha), (10, 30, .1))
                    pred = getattr(cli, "predict_" + state)([
                        "--with-dc" if dc else "--no-dc", "--data-root", "independent",
                        "--out", "external", "--checkpoint", "best.pt", "--diagnostics", "fit.npz"])
                    self.assertEqual((pred.command, pred.state, pred.with_dc, pred.labels),
                                     ("predict", state, dc, False))

    @patch.object(cli, "run", side_effect=parse)
    def test_named_classifier_uses_all_bundled_examples(self, dispatch):
        demo = cli.train_classification([])
        self.assertEqual(demo.samples_per_class, 0)
        for state in ("monomer", "dimer", "trimer", "tetramer"):
            files = (Path(getattr(demo, state + "_root")) / "processed").glob("data_*.pt")
            self.assertEqual(len(list(files)), 10)

    def test_historical_dimer_npz_metadata(self):
        old = dict(target_order=["AP1", "DR1", "RD", "LF"], checkpoint_sha256="A",
                   embedding="quantile_pool_before_mlp")
        spec = RegressionSpec()
        new = dict(old, target_order=list(spec.targets), model_variant=spec.variant, target_encoding=spec.encoding)
        self.assertEqual(diagnostic_schema(old), new)
        self.assertNotEqual(diagnostic_schema(dict(new, target_encoding="LFx20")), new)
        self.assertNotEqual(diagnostic_schema(dict(old, checkpoint_sha256="B")), new)
