"""Numerical/statistical checks runnable without PyTorch or user data."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from deepfisik.diagnostics.regression import RegressionDiagnostics, regression_metrics
from deepfisik.diagnostics.common import conformal_quantile
from deepfisik.data.splits import make_splits, validate_splits
from deepfisik.data.regression_schema import RegressionSpec

SPEC = RegressionSpec("dimer", True)
N_TARGETS = len(SPEC.targets)


def fitted(coverage="marginal"):
    rng = np.random.default_rng(1234)
    ref = rng.normal(size=(300, 3))
    val, cal = rng.normal(size=(300, 3)), rng.normal(size=(600, 3))
    def truth(z):
        return rng.normal(size=(len(z), N_TARGETS)) * (.2 + np.abs(z[:, :1])) * np.arange(1, N_TARGETS + 1)
    diagnostic = RegressionDiagnostics(k=5, local_k=25, coverage=coverage).fit(
        ref, val, truth(val), np.zeros((len(val), N_TARGETS)), cal, truth(cal), np.zeros((len(cal), N_TARGETS)),
        reference_ids=[f"train_{i}" for i in range(len(ref))],
        validation_ids=[f"val_{i}" for i in range(len(val))],
        calibration_ids=[f"cal_{i}" for i in range(len(cal))],
        reference_y=np.abs(rng.normal(size=(len(ref), N_TARGETS))), metadata={"model": "test", "target_order": list(SPEC.targets)})
    return diagnostic, rng, truth


class DiagnosticsTests(unittest.TestCase):
    def test_default_and_custom_split_fractions(self):
        splits = make_splits(29500)
        self.assertEqual([len(splits[k]) for k in ("train", "validation", "calibration", "test")],
                         [23600, 1475, 2950, 1475])
        custom = make_splits(100, fractions=(.6, .15, .15, .1))
        self.assertEqual([len(v) for v in custom.values()], [60, 15, 15, 10])
        for fractions in ((.8, .05, .1, 0), (.8, .1, .1, .1), (1,), (.8, .05, .1, np.nan)):
            with self.assertRaises(ValueError):
                make_splits(100, fractions=fractions)
        with self.assertRaisesRegex(ValueError, "cannot fill"):
            make_splits(10)

    def test_dc_quantile_and_interval_are_calibrated_in_physical_units(self):
        # A known DC residual in original units must remain exactly that radius.
        z = np.zeros((100, 2))
        prediction = np.tile([.2, 1., 10., .5, .08], (100, 1))
        val_y = prediction + [.01, .1, 1., .01, .01]
        cal_y = prediction + [.02, .2, 2., .02, .03]
        d = RegressionDiagnostics().fit(z, z, val_y, prediction, z, cal_y, prediction,
            reference_ids=[f"r{i}" for i in range(100)],
            validation_ids=[f"v{i}" for i in range(100)],
            calibration_ids=[f"c{i}" for i in range(100)], metadata={"target_order": list(SPEC.targets)})
        self.assertEqual(d.interval_q.shape, (5,))
        self.assertAlmostEqual(d.interval_q[4], 3.)
        out = d.predict(z[:1], prediction[:1])
        self.assertAlmostEqual(out["lower"][0, 4], .05)
        self.assertAlmostEqual(out["upper"][0, 4], .11)

    def test_order_statistic_and_small_sample(self):
        scores = np.arange(1., 10.)
        self.assertEqual(conformal_quantile(scores, .1), 9.)
        self.assertEqual(conformal_quantile(scores, .2), 8.)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertTrue(np.isinf(conformal_quantile(scores, .01)))
        with self.assertRaises(ValueError):
            conformal_quantile(scores, 1.)

    def test_group_splits_no_leakage(self):
        groups = np.repeat(np.arange(40), 3)
        splits = make_splits(len(groups), groups=groups)
        validate_splits(splits, len(groups), groups)
        self.assertEqual(splits, make_splits(len(groups), groups=groups))
        bad = {k: list(v) for k, v in splits.items()}
        bad["test"][0] = bad["train"][0]
        with self.assertRaises(ValueError):
            validate_splits(bad, len(groups), groups)

    def test_training_only_scaler_and_far_shift(self):
        d, _, _ = fitted()
        ref = np.random.default_rng(1234).normal(size=(300, 3))
        np.testing.assert_allclose(d.mean, ref.mean(axis=0))
        out = d.predict(np.full((3, 3), 100.), np.zeros((3, N_TARGETS)))
        np.testing.assert_allclose(out["ood_p"], 1 / 601)
        self.assertTrue((out["latent_support"] == "unsupported").all())

    def test_tied_scores_are_conservative(self):
        z = np.zeros((100, 2))
        y = np.zeros((100, N_TARGETS))
        d = RegressionDiagnostics().fit(z, z, y, y, z, y, y,
            reference_ids=[f"r{i}" for i in range(100)],
            validation_ids=[f"v{i}" for i in range(100)],
            calibration_ids=[f"c{i}" for i in range(100)], metadata={"target_order": list(SPEC.targets)})
        out = d.predict(z[:1], y[:1])
        self.assertEqual(out["ood_p"][0], 1.)
        self.assertEqual(out["latent_support"][0], "supported")
        np.testing.assert_array_equal(out["lower"], y[:1])

    def test_overlap_rejected(self):
        z, y = np.zeros((40, 2)), np.zeros((40, N_TARGETS))
        ids = [str(i) for i in range(40)]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            RegressionDiagnostics().fit(z, z, y, y, z, y, y,
                reference_ids=ids, validation_ids=ids, calibration_ids=ids, metadata={"target_order": list(SPEC.targets)})

    def test_serialization_and_model_binding(self):
        d, _, _ = fitted()
        z, pred = np.ones((2, 3)), np.zeros((2, N_TARGETS))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "diagnostics.npz"
            d.save(path)
            restored = RegressionDiagnostics.load(path, {"model": "test", "target_order": list(SPEC.targets)})
            for key, value in d.predict(z, pred).items():
                np.testing.assert_array_equal(value, restored.predict(z, pred)[key])
            with self.assertRaisesRegex(ValueError, "different checkpoint"):
                RegressionDiagnostics.load(path, {"model": "wrong"})

    def test_marginal_coverage_and_variable_width(self):
        d, rng, truth = fitted()
        z = rng.normal(size=(4000, 3))
        y, pred = truth(z), np.zeros((len(z), N_TARGETS))
        out = d.predict(z, pred)
        coverage = ((y >= out["lower"]) & (y <= out["upper"])).mean(axis=0)
        self.assertTrue(((coverage > .84) & (coverage < .97)).all(), coverage)
        width = out["upper"][:, 0] - out["lower"][:, 0]
        self.assertGreater(width[np.abs(z[:, 0]) > 1.5].mean(), width[np.abs(z[:, 0]) < .3].mean())
        rows = regression_metrics(y, pred, out, SPEC.targets)
        self.assertEqual(len([r for r in rows if r["subset"] == "all"]), N_TARGETS)

    def test_joint_coverage(self):
        d, rng, truth = fitted("joint")
        z = rng.normal(size=(4000, 3))
        y, pred = truth(z), np.zeros((len(z), N_TARGETS))
        out = d.predict(z, pred)
        coverage = ((y >= out["lower"]) & (y <= out["upper"])).all(axis=1).mean()
        self.assertGreater(coverage, .83)
        self.assertLess(coverage, .97)

    def test_invalid_inputs_rejected(self):
        d, _, _ = fitted()
        with self.assertRaises(ValueError):
            d.predict(np.ones((2, 4)), np.zeros((2, N_TARGETS)))
        with self.assertRaises(ValueError):
            d.predict(np.full((2, 3), np.nan), np.zeros((2, N_TARGETS)))


if __name__ == "__main__":
    unittest.main()
