"""Compatibility checks run without a PyTorch installation."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from deepfisik.training.settings import (finetune_setup, check_finetune_features,
                                      check_finetune_data_root, validate_training_options)
from deepfisik.data.regression_schema import RegressionSpec

SPEC = RegressionSpec("dimer")
TARGETS = SPEC.targets
MODEL_VARIANT, TARGET_ENCODING = SPEC.variant, SPEC.encoding


class TrainingConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.transform = dict(version="original_newTransform3_clone_v1", node_slice=[0, 3])
        self.names = dict(node=["x", "y", "intensity"], edge=["distance", "intensity_change"])
        self.checkpoint = dict(
            model_variant=MODEL_VARIANT, target_order=list(TARGETS), target_encoding=TARGET_ENCODING,
            model_state_dict={head + "." + param: "tensor" for head in SPEC.head_names
                              for param in ("weight", "bias")}, time_step=.1,
            model_params=dict(model_layers=[2], node_model_embedding_size=[24],
                              model_feature_size=[3], model_edge_dim=[2], model_batch_size=[200]),
            run_metadata=dict(transform=self.transform, feature_names=self.names))

    def test_inherits_architecture_and_time_step_without_mutating_source(self):
        before = deepcopy(self.checkpoint)
        params, time_step, meta = finetune_setup(self.checkpoint, None, self.transform, 20)
        self.assertEqual(time_step, .1)
        self.assertEqual(params["model_layers"], [2])
        self.assertEqual(params["model_batch_size"], [20])
        params["model_layers"][0] = 99
        meta["feature_names"]["node"][0] = "changed"
        self.assertEqual(self.checkpoint, before)

    def test_old_dimer_checkpoint_is_accepted_without_changing_source_or_scaling(self):
        old = deepcopy(self.checkpoint)
        old.update(target_order=["AP1", "DR1", "RD", "LF"],
                   target_encoding="AP1x50_DR1x20dt_RD_LFx20_v1")
        self.assertEqual(finetune_setup(old, None, self.transform, 20),
                         finetune_setup(self.checkpoint, None, self.transform, 20))
        self.assertEqual(old["target_order"][0], "AP1")
        old["target_encoding"] = old["target_encoding"].replace("LFx20", "LFx10")
        with self.assertRaisesRegex(ValueError, "Incompatible dimer checkpoint"):
            finetune_setup(old, None, self.transform, 20)

    def test_rejects_wrong_outputs_or_incompatible_target_scaling(self):
        for field, value in (("target_order", list(TARGETS[:-1])),
                             ("target_encoding", SPEC.encoding.replace("LFx20", "LFx10")),
                             ("model_variant", "older_model")):
            with self.subTest(field=field):
                ckpt = deepcopy(self.checkpoint)
                ckpt[field] = value
                with self.assertRaisesRegex(ValueError, "Incompatible dimer checkpoint"):
                    finetune_setup(ckpt, None, self.transform, 200)

    def test_rejects_missing_architecture_or_weights(self):
        for field in ("model_params", "model_state_dict"):
            ckpt = deepcopy(self.checkpoint)
            del ckpt[field]
            with self.assertRaisesRegex(ValueError, "model_state_dict and model_params"):
                finetune_setup(ckpt, None, self.transform, 200)

    def test_rejects_changed_or_unknown_preprocessing(self):
        for meta in ({}, dict(transform=dict(version="different"))):
            ckpt = deepcopy(self.checkpoint)
            ckpt["run_metadata"] = meta
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                finetune_setup(ckpt, None, self.transform, 200)

    def test_rejects_invalid_checkpoint_time_step(self):
        for value in (None, 0, -.1, float("nan"), float("inf")):
            ckpt = deepcopy(self.checkpoint)
            ckpt["time_step"] = value
            with self.assertRaisesRegex(ValueError, "time_step"):
                finetune_setup(ckpt, None, self.transform, 200)

    def test_rejects_override_of_time_step(self):
        for value in (.2, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "time-step"):
                finetune_setup(self.checkpoint, value, self.transform, 200)
        self.assertEqual(finetune_setup(self.checkpoint, .1, self.transform, 200)[1], .1)

    def test_feature_counts_and_named_column_order_must_match(self):
        params = self.checkpoint["model_params"]
        check_finetune_features(params, 3, 2, self.names, deepcopy(self.names))
        for node_dim, edge_dim in ((4, 2), (3, 3)):
            with self.assertRaisesRegex(ValueError, "feature counts"):
                check_finetune_features(params, node_dim, edge_dim, self.names)
        swapped = deepcopy(self.names)
        swapped["edge"].reverse()
        with self.assertRaisesRegex(ValueError, "column order"):
            check_finetune_features(params, 3, 2, self.names, swapped)

    def test_same_source_data_cannot_be_reshuffled_into_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "old"
            meta = dict(dataset_root=str(root), splits_sha256="original")
            for digest in (None, "newsplit"):
                with self.assertRaisesRegex(ValueError, "original --splits"):
                    check_finetune_data_root(meta, root, digest)
            check_finetune_data_root(meta, root, "original")
            check_finetune_data_root(meta, Path(tmp) / "new")

    def test_ancestor_dataset_cannot_be_silently_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, recent, new = [str(Path(tmp) / name) for name in ("old", "recent", "new")]
            meta = dict(dataset_root=recent, ancestor_dataset_roots=[old])
            with self.assertRaisesRegex(ValueError, "training history"):
                check_finetune_data_root(meta, old)
            check_finetune_data_root(meta, new)

    def test_invalid_learning_rate_and_scheduler_settings_fail(self):
        options = dict(learning_rate=1e-5, weight_decay=.001, n_epochs=100, patience=20,
                       min_delta=0., scheduler="plateau", lr_patience=5, lr_factor=.5, min_lr=1e-7)
        validate_training_options(**options)
        for key, value in (("learning_rate", 0), ("learning_rate", float("nan")),
                           ("weight_decay", -1), ("n_epochs", 0), ("patience", 0),
                           ("min_delta", -1), ("scheduler", "unknown"), ("lr_patience", -1),
                           ("lr_factor", 1), ("min_lr", 1e-3)):
            with self.subTest(key=key, value=value):
                bad = dict(options, **{key: value})
                with self.assertRaises(ValueError):
                    validate_training_options(**bad)


if __name__ == "__main__":
    unittest.main()
