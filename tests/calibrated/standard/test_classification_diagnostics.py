"""Numerical classification calibration/OOD tests; no PyTorch dependency."""
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np

from deepfisik.calibrated.standard.classificationDiagnostics import (CLASS_NAMES, ClassificationDiagnostics, class_indices,
    probabilities, nll, fit_temperature, sample_class_rows, stratified_splits, classification_metrics, reliability_bins)


def fixture(cal_per_class=200):
    rng = np.random.default_rng(27)
    def sample(n_per_class):
        y = np.repeat(np.arange(4), n_per_class)
        logits = rng.normal(size=(len(y), 4))
        logits[np.arange(len(y)), y] += 1.5
        return rng.normal(size=(len(y), 3)), 4 * logits, y
    ref = rng.normal(size=(300, 3))
    _, val, vy = sample(100)
    z, cal, cy = sample(cal_per_class)
    obj = ClassificationDiagnostics(k=5).fit(ref, val, vy, z, cal, cy,
        reference_ids=[f"r{i}" for i in range(len(ref))],
        validation_ids=[f"v{i}" for i in range(len(val))],
        calibration_ids=[f"c{i}" for i in range(len(cal))], metadata={"checkpoint": "fixture"})
    return obj, sample, ref


class ClassificationDiagnosticsTests(unittest.TestCase):
    def test_balanced_sample_and_requested_split(self):
        y = np.repeat(np.arange(4), [5400, 5100, 5300, 5200])
        rows = sample_class_rows(y, 5000)
        np.testing.assert_equal(rows, sample_class_rows(y, 5000))
        self.assertEqual(len(np.unique(rows)), 20000)
        splits = stratified_splits(y[rows])
        for indices, count in zip(splits.values(), [4000, 250, 500, 250]):
            np.testing.assert_equal(np.bincount(y[rows][indices]), [count] * 4)
        with self.assertRaisesRegex(ValueError, "found"):
            sample_class_rows(y, 5200)

    def test_user_class_mapping_and_label_conversion(self):
        self.assertEqual(CLASS_NAMES, ("monomers", "dimers", "trimers", "tetramers"))
        np.testing.assert_array_equal(class_indices(np.eye(4)), np.arange(4))
        np.testing.assert_array_equal(class_indices([[0], [3]]), [0, 3])
        with self.assertRaises(ValueError):
            class_indices([[.5, .5, 0, 0]])
        with self.assertRaises(ValueError):
            class_indices([1.5, 2])

    def test_stable_probabilities_and_temperature_validation(self):
        p = probabilities([[10000., 9999., -10000., 0.]])
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        self.assertTrue(np.isfinite(p).all())
        with self.assertRaises(ValueError):
            probabilities([[1, 2, 3, 4]], 0.)

    def test_temperature_reduces_nll_and_preserves_ranking(self):
        rng = np.random.default_rng(31)
        logits = rng.normal(size=(3000, 4))
        p = probabilities(logits)
        labels = np.array([rng.choice(4, p=row) for row in p])
        logits *= 4
        temperature = fit_temperature(logits, labels)
        self.assertGreater(temperature, 1.)
        self.assertLess(nll(logits, labels, temperature), nll(logits, labels))
        np.testing.assert_array_equal(probabilities(logits).argmax(1), probabilities(logits, temperature).argmax(1))

    def test_stratified_groups_do_not_leak(self):
        labels = np.repeat(np.arange(4), 60)
        groups = np.repeat(np.arange(80), 3).astype(str)
        splits = stratified_splits(labels, groups=groups)
        self.assertEqual(splits, stratified_splits(labels, groups=groups))
        seen = set()
        for indices in splits.values():
            self.assertEqual(set(labels[indices]), set(range(4)))
            current = set(groups[indices])
            self.assertFalse(seen & current)
            seen |= current
        bad = groups.copy()
        bad[-1] = bad[0]
        with self.assertRaises(ValueError):
            stratified_splits(labels, groups=bad)

    def test_reference_only_scaling(self):
        obj, _, ref = fixture()
        np.testing.assert_allclose(obj.mean, ref.mean(0))
        np.testing.assert_allclose(obj.std, ref.std(0))

    def test_high_confidence_can_still_be_ood(self):
        obj, _, _ = fixture()
        report = obj.predict(np.full((1, 3), 100.), np.array([[1000., 0., 0., 0.]]))
        self.assertGreater(report["confidence"][0], .999)
        self.assertEqual(report["latent_support"][0], "unsupported")
        self.assertTrue(report["review_required"][0])
        self.assertAlmostEqual(report["ood_p"][0], 1 / 801)

    def test_class_conditional_set_coverage(self):
        obj, sample, _ = fixture(500)
        z, logits, labels = sample(1500)
        report = obj.predict(z, logits)
        covered = report["prediction_set"][np.arange(len(labels)), labels]
        for c in range(4):
            coverage = covered[labels == c].mean()
            self.assertGreater(coverage, .84)
            self.assertLess(coverage, .97)
        metrics = classification_metrics(logits, labels, report, obj.temperature)
        self.assertEqual(len([row for row in metrics if row["subset"].startswith("class_")]), 4)

    def test_round_trip_and_wrong_checkpoint_rejected(self):
        obj, sample, _ = fixture()
        z, logits, _ = sample(2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "classification.npz"
            obj.save(path)
            loaded = ClassificationDiagnostics.load(path, {"checkpoint": "fixture"})
            for key, value in obj.predict(z, logits).items():
                np.testing.assert_array_equal(value, loaded.predict(z, logits)[key])
            with self.assertRaises(ValueError):
                ClassificationDiagnostics.load(path, {"checkpoint": "wrong"})

    def test_empty_sets_are_reported_not_forced_to_top_class(self):
        y = np.repeat(np.arange(4), 25)
        logits = np.eye(4)[y] * 1000
        z = np.zeros((100, 3))
        obj = ClassificationDiagnostics(k=2).fit(z, logits, y, z, logits, y,
            reference_ids=[f"r{i}" for i in range(100)], validation_ids=[f"v{i}" for i in range(100)],
            calibration_ids=[f"c{i}" for i in range(100)])
        report = obj.predict(z[:1], np.zeros((1, 4)))
        self.assertEqual(report["prediction_set_size"][0], 0)
        self.assertTrue(report["review_required"][0])

    def test_too_few_per_class_returns_all_classes(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj, sample, _ = fixture(2)
        z, logits, _ = sample(1)
        self.assertTrue(np.isinf(obj.set_q).all())
        self.assertTrue((obj.predict(z, logits)["prediction_set_size"] == 4).all())

    def test_fitting_overlap_rejected(self):
        z = np.zeros((40, 3))
        y = np.repeat(np.arange(4), 10)
        logits = np.eye(4)[y]
        ids = [str(i) for i in range(40)]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            ClassificationDiagnostics().fit(z, logits, y, z, logits, y,
                reference_ids=ids, validation_ids=ids, calibration_ids=ids)

    def test_reliability_counts_include_probability_one(self):
        bins = reliability_bins(np.eye(4), np.arange(4))
        self.assertEqual(sum(row["n"] for row in bins), 4)
        self.assertEqual(bins[-1]["mean_confidence"], 1.)
        self.assertEqual(bins[-1]["accuracy"], 1.)


if __name__ == "__main__":
    unittest.main()
