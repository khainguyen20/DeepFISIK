"""Numbered graph fields, previous dimer artifacts, and checkpoint head identity."""
import importlib.util
from pathlib import Path
import pickletools
from types import SimpleNamespace
import unittest
from zipfile import ZipFile

import pandas as pd

from deepfisik.data.interaction_labels import (
    DC_ENCODING, DIMER_TARGETS, INTERACTION_FIELDS, canonical_dimer_columns,
    canonical_dimer_metadata, dimer_target_value,
)
from deepfisik.models.checkpoint_heads import canonical_interaction_state


class InteractionLabelTests(unittest.TestCase):
    def test_graph_schemas_match_both_bundled_collections(self):
        root = Path(__file__).resolve().parents[3] / "Datasets"
        eligible = {"AP", "DR", "AP1", "DR1", "AP2", "DR2", "AP3", "DR3", "AP4", "DR4"}
        for collection in ("Images", "PureSimulations"):
            for state, fields in INTERACTION_FIELDS.items():
                files = sorted((root / collection / (state.title() + "Dataset") / "processed").glob("data_*.pt"))
                self.assertTrue(files)
                for path in files:
                    with self.subTest(file=path), ZipFile(path) as archive:
                        metadata = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
                        keys = {v for _, v, _ in pickletools.genops(archive.read(metadata)) if isinstance(v, str)}
                        self.assertEqual(keys & eligible, set(fields))
                        self.assertTrue({"RD", "LF", "DC"}.issubset(keys))

    def test_single_pair_aliases_and_zero(self):
        for suffix in ("2", "1", ""):
            g = SimpleNamespace(**{"AP"+suffix: 0., "DR"+suffix: 3.})
            self.assertEqual(dimer_target_value(g, "AP2"), 0.)
            self.assertEqual(dimer_target_value(g, "DR2"), 3.)
        self.assertEqual(dimer_target_value(SimpleNamespace(AP2=0., AP1=.3, AP=.4), "AP2"), 0.)
        self.assertIsNone(dimer_target_value(SimpleNamespace(AP3=.3), "AP2"))

    def test_numbered_columns_for_predictions_intervals_and_loss_history(self):
        for ap, dr in (("AP", "DR"), ("AP1", "DR1"), ("AP2", "DR2")):
            frame = pd.DataFrame({ap + "_prediction": [.2], dr + "_upper": [3.],
                                  "train_" + ap + "_mse_scaled": [2.], "ood_p": [.6]})
            read = canonical_dimer_columns(frame, ("{}_prediction", "{}_upper", "train_{}_mse_scaled"))
            self.assertEqual(list(read), ["AP2_prediction", "DR2_upper", "train_AP2_mse_scaled", "ood_p"])
            self.assertEqual(read.iloc[0].tolist(), [.2, 3., 2., .6])
        bad = pd.DataFrame({"AP1_lower": [.1], "AP2_lower": [.2]})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            canonical_dimer_columns(bad, ("{}_lower",))

    def test_legacy_metadata_keeps_order_hash_and_scaling_checks(self):
        for extra in ([], ["DC"]):
            old = dict(target_order=["AP1", "DR1", "RD", "LF"] + extra, checkpoint_sha256="unchanged")
            expected = dict(target_order=list(DIMER_TARGETS) + extra, checkpoint_sha256="unchanged")
            if extra:
                old["target_encoding"] = "AP1x50_DR1x20dt_RD_LFx10_DC30sqrt2Ddt_v1"
                expected["target_encoding"] = DC_ENCODING
            self.assertEqual(canonical_dimer_metadata(old), expected)
            self.assertEqual(old["target_order"][0], "AP1")
        wrong = dict(target_order=["DR1","AP1","RD","LF","DC"], target_encoding="LFx20")
        self.assertEqual(canonical_dimer_metadata(wrong), wrong)

    def test_all_legacy_heads_move_once_and_new_heads_are_preserved(self):
        cases = {
            "dimer": (("AP", "DR"), ("AP2", "DR2")),
            "trimer": (("AP1", "AP2", "DR1", "DR2"), ("AP2", "AP3", "DR2", "DR3")),
            "tetramer": (("AP1", "AP2", "AP3", "DR1", "DR2", "DR3"),
                         ("AP2", "AP3", "AP4", "DR2", "DR3", "DR4")),
        }
        for model_name, (old, current) in cases.items():
            state = {"module."+name+"Out.weight": i for i, name in enumerate(old)}
            state["module.RDOut.bias"] = 23
            expected = {name+"Out.weight": i for i, name in enumerate(current)}
            expected["RDOut.bias"] = 23
            self.assertEqual(canonical_interaction_state(state, model_name), expected)
            self.assertEqual(canonical_interaction_state(expected, model_name), expected)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
    def test_all_legacy_regressors_match_fields_and_head_order_in_both_batch_formats(self):
        import torch
        from deepfisik.training.interaction_batches import interaction_losses

        labels = dict(DC=.4, AP2=.1, AP3=.2, AP4=.3, DR2=3., DR3=4., DR4=5., RD=6., LF=.7)
        graph = SimpleNamespace(**{k: torch.tensor([v]) for k, v in labels.items()})
        graph.x = torch.ones(2, 3)
        graph.edge_attr = torch.ones(2, 1)
        graph.edge_index = torch.tensor([[0, 1], [1, 0]])
        graph.batch = torch.zeros(2, dtype=torch.long)
        # Expected values are independent of the registry and distinct for every stage.
        dc = (2 * .4 * .1) ** .5 * 30
        expected = {"dimer": [dc, 5., 6., 6., 7.],
                    "trimer": [dc, 5., 10., 6., 8., 6., 7.],
                    "tetramer": [dc, 5., 10., 15., 6., 8., 10., 6., 7.]}
        for state, values in expected.items():
            for batch in (graph, [graph, graph]):
                count = len(batch) if isinstance(batch, list) else 1
                heads = [torch.full((count, 1), float(v)) for v in values]
                def model(*args):
                    return (None, None, None, *heads)
                def criterion(targets, predictions):
                    for measured, prediction in zip(targets, predictions):
                        torch.testing.assert_close(measured, prediction)
                    return len(targets)
                with self.subTest(state=state, count=count):
                    self.assertEqual(interaction_losses(model, batch, "cpu", .1, criterion, state), len(values))
