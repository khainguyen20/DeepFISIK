"""Numerical checks for target identity, unit conversions, intervals and OOD on all variants."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from deepfisik.data.regression_schema import RegressionSpec, convert_column
from deepfisik.diagnostics.regression import RegressionDiagnostics, prediction_frame, regression_metrics


class RegressionVariantTests(unittest.TestCase):
    def test_units_order_and_calibration_per_column(self):
        names = {"dimer": ("AP2", "DR2"), "trimer": ("AP2", "AP3", "DR2", "DR3"),
                 "tetramer": ("AP2", "AP3", "AP4", "DR2", "DR3", "DR4")}
        labels = {"AP2": .12, "AP3": .17, "AP4": .24, "DR2": 2., "DR3": 3., "DR4": 4.,
                  "RD": 7., "LF": .45, "DC": .08}
        encoded = {"AP2": 6., "AP3": 8.5, "AP4": 12., "DR2": 4., "DR3": 6., "DR4": 8.,
                   "RD": 7., "LF": 4.5, "DC": 30 * np.sqrt(.016)}
        z = np.arange(100).reshape(-1, 1)
        for state, kinetics in names.items():
            for dc in (False, True):
                spec = RegressionSpec(state, dc)
                targets = kinetics + ("RD", "LF") + (("DC",) if dc else ())
                with self.subTest(state=state, dc=dc), tempfile.TemporaryDirectory() as temp:
                    self.assertEqual(spec.targets, targets)
                    for name in targets:
                        value = np.asarray([labels[name]])
                        raw = convert_column(value, name, .1)
                        np.testing.assert_allclose(raw, encoded[name])
                        np.testing.assert_allclose(convert_column(raw, name, .1, decode=True), value)
                    center = np.tile([labels[name] for name in targets], (len(z), 1))
                    radius = np.arange(1, len(targets) + 1) * .001
                    metadata = dict(target_order=list(targets), target_encoding=spec.encoding,
                                    model_variant=spec.variant, checkpoint_sha256="model-A")
                    spec.validate_checkpoint(metadata)
                    for field, wrong in (("target_order", list(reversed(targets))),
                                         ("target_encoding", "LFx20"), ("model_variant", "another model")):
                        with self.assertRaises(ValueError):
                            spec.validate_checkpoint(dict(metadata, **{field: wrong}))
                    d = RegressionDiagnostics(k=2, local_k=2).fit(
                        z, z, center + radius, center, z, center + 2 * radius, center,
                        reference_ids=["r"+str(i) for i in range(len(z))],
                        validation_ids=["v"+str(i) for i in range(len(z))],
                        calibration_ids=["c"+str(i) for i in range(len(z))], metadata=metadata)
                    path = Path(temp) / "diagnostics.npz"
                    d.save(path)
                    with self.assertRaises(ValueError):
                        RegressionDiagnostics.load(path, dict(metadata, checkpoint_sha256="model-B"))
                    restored = RegressionDiagnostics.load(path, metadata)
                    report = restored.predict([[55], [1e9]], center[:2])
                    self.assertEqual(list(report["latent_support"]), ["supported", "unsupported"])
                    extracted = {"truth": center[:2] + radius, "predictions": center[:2]}
                    frame = prediction_frame(extracted, report, ["a", "b"], targets=targets)
                    for j, name in enumerate(targets):
                        for suffix, delta in (("true", radius[j]), ("prediction", 0),
                                              ("lower", -2*radius[j]), ("upper", 2*radius[j])):
                            np.testing.assert_allclose(frame[f"{name}_{suffix}"], labels[name] + delta)
                    metrics = regression_metrics(extracted["truth"], center[:2], report, targets)
                    self.assertEqual([r["parameter"] for r in metrics if r["subset"] == "all"], list(targets))
