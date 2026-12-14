"""PyTorch/PyG checks; explicitly skipped if those dependencies are unavailable."""

import importlib.util
import unittest
from deepfisik.data.regression_schema import RegressionSpec

SPEC = RegressionSpec("dimer", True)
TARGETS = SPEC.targets

AVAILABLE = (importlib.util.find_spec("torch") is not None
             and importlib.util.find_spec("torch_geometric") is not None)


@unittest.skipUnless(AVAILABLE, "PyTorch and PyTorch Geometric are required")
class WorkflowTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch_geometric.data import Data
        self.torch = torch
        self.graph = Data(
            x=torch.tensor([[0., 0., .5], [2., 0., 1.], [0., 3., 1.5], [2., 3., .8]]),
            edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]),
            edge_attr=torch.tensor([[.1, .2], [.3, .4], [.2, .5], [.6, .1]]),
            AP2=torch.tensor([.4]), DR2=torch.tensor([2.]),
            RD=torch.tensor([10.]), LF=torch.tensor([.7]), DC=torch.tensor([.08]))

    def test_five_targets_and_dc_units_at_multiple_time_steps(self):
        from deepfisik.inference.regression import physical_targets, encode_targets, decode_predictions
        y = physical_targets(self.graph, "cpu", SPEC)
        self.assertEqual(tuple(y.shape), (1, 5))
        for time_step in (.01, .1, .5):
            encoded = encode_targets(y, time_step, SPEC)
            self.torch.testing.assert_close(encoded[:, 4],
                                            30 * self.torch.sqrt(2 * y[:, 4] * time_step))
            self.torch.testing.assert_close(decode_predictions(encoded, time_step, SPEC), y)
        y[:, 4] = 0
        self.torch.testing.assert_close(decode_predictions(encode_targets(y, .1, SPEC), .1, SPEC), y)

    def test_dc_label_required_for_fitting_and_invalid_dc_rejected(self):
        from deepfisik.inference.regression import physical_targets, encode_targets
        graph = self.graph.clone()
        del graph.DC
        with self.assertRaisesRegex(ValueError, "missing.*DC"):
            physical_targets(graph, "cpu", SPEC)
        for bad in (-.1, float("nan"), float("inf")):
            graph.DC = self.torch.tensor([bad])
            with self.assertRaisesRegex(ValueError, "finite"):
                physical_targets(graph, "cpu", SPEC)
        y = physical_targets(self.graph, "cpu", SPEC)
        for dt in (0, -.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "time_step"):
                encode_targets(y, dt, SPEC)

    def test_prediction_csv_includes_dc_and_review_flag(self):
        import numpy as np
        from deepfisik.diagnostics.regression import prediction_frame
        pred = np.array([[.4, 2., 10., .7, -.01], [.4, 2., 10., .7, .08]])
        diagnostics = dict(lower=pred - .1, upper=pred + .1,
                           ood_distance=[0., 0.], ood_p=[1., 1.],
                           latent_support=["supported", "supported"],
                           nearest_reference_id=["r0", "r0"])
        frame = prediction_frame(dict(predictions=pred), diagnostics, ["a", "b"], targets=SPEC.targets)
        self.assertTrue(frame.loc[0, "invalid_physical_prediction"])
        self.assertFalse(frame.loc[1, "review_required"])
        self.assertIn("DC_lower", frame)
        self.assertIn("DC_upper", frame)

    def test_numpy_and_scalar_labels_direct_and_transformed(self):
        import numpy as np
        from deepfisik.inference.regression import GraphTransform, physical_targets
        expected = physical_targets(self.graph, "cpu", SPEC)
        for constructor in (lambda x: np.array(x), lambda x: np.array([x]),
                            lambda x: np.array([[x]]), np.float64, float, lambda x: [x]):
            graph = self.graph.clone()
            for j, name in enumerate(TARGETS):
                setattr(graph, name, constructor(float(expected[0, j])))
            self.torch.testing.assert_close(physical_targets(graph, "cpu", SPEC), expected)
            transformed = GraphTransform(SPEC)(graph)
            self.torch.testing.assert_close(physical_targets(transformed, "cpu", SPEC), expected)
            for name in TARGETS:
                self.assertEqual(getattr(transformed, name).dtype, self.torch.float32)
                self.assertEqual(tuple(getattr(transformed, name).shape), (1,))
                self.assertFalse(isinstance(getattr(graph, name), self.torch.Tensor))

    def test_mixed_numpy_tensor_labels_and_aliases_batch_in_both_orders(self):
        import numpy as np
        from torch_geometric.data import Batch
        from deepfisik.inference.regression import GraphTransform, physical_targets
        legacy = self.graph.clone()
        for name in TARGETS:
            setattr(legacy, name, getattr(legacy, name).numpy().copy())
        legacy.AP, legacy.DR = legacy.AP2, legacy.DR2
        del legacy.AP2
        del legacy.DR2
        # Copies of labels must not share the original NumPy storage.
        transformed = GraphTransform(SPEC)(legacy)
        transformed.LF.zero_()
        np.testing.assert_allclose(legacy.LF, self.graph.LF.numpy())
        for graphs in ([legacy, self.graph], [self.graph, legacy]):
            expected = self.torch.cat([physical_targets(g, "cpu", SPEC) for g in graphs])
            batch = Batch.from_data_list([GraphTransform(SPEC)(g) for g in graphs])
            self.torch.testing.assert_close(physical_targets(batch, "cpu", SPEC), expected)

    def test_legacy_ap_dr_names_and_original_graph_preserved(self):
        from deepfisik.inference.regression import GraphTransform, physical_targets
        expected = physical_targets(self.graph, "cpu", SPEC)
        legacy = self.graph.clone()
        legacy.AP, legacy.DR = legacy.AP2, legacy.DR2
        del legacy.AP2
        del legacy.DR2
        self.torch.testing.assert_close(physical_targets(legacy, "cpu", SPEC), expected)
        transformed = GraphTransform(SPEC)(legacy)
        self.torch.testing.assert_close(physical_targets(transformed, "cpu", SPEC), expected)
        self.assertIn("AP", legacy)
        self.assertIn("DR", legacy)
        self.assertNotIn("AP2", legacy)
        self.assertNotIn("DR2", legacy)
        self.assertNotIn("AP", transformed)
        self.assertNotIn("DR", transformed)

    def test_mixed_legacy_and_canonical_labels_batch_in_both_orders(self):
        from torch_geometric.data import Batch
        from deepfisik.inference.regression import GraphTransform, physical_targets
        legacy = self.graph.clone()
        legacy.AP, legacy.DR = legacy.AP2, legacy.DR2
        del legacy.AP2
        del legacy.DR2
        # Include zero-valued labels to check aliases are not selected by truthiness.
        legacy.AP.zero_()
        legacy.DR.zero_()
        for graphs in ([legacy, self.graph], [self.graph, legacy]):
            expected = self.torch.cat([physical_targets(g, "cpu", SPEC) for g in graphs])
            batch = Batch.from_data_list([GraphTransform(SPEC)(g) for g in graphs])
            self.torch.testing.assert_close(physical_targets(batch, "cpu", SPEC), expected)

    def test_all_three_dimer_schemas_share_one_batch(self):
        from torch_geometric.data import Batch
        from deepfisik.inference.regression import GraphTransform, physical_targets
        graphs = []
        for suffix in ("2", "1", ""):
            graph = self.graph.clone()
            if suffix != "2":
                setattr(graph, "AP" + suffix, graph.AP2)
                setattr(graph, "DR" + suffix, graph.DR2)
                del graph.AP2
                del graph.DR2
            graphs.append(GraphTransform(SPEC)(graph))
        batch = Batch.from_data_list(graphs)
        expected = physical_targets(self.graph, "cpu", SPEC).repeat(3, 1)
        self.torch.testing.assert_close(physical_targets(batch, "cpu", SPEC), expected)
        for alias in ("AP", "AP1", "DR", "DR1"):
            self.assertNotIn(alias, batch)
        self.assertIn("AP2", batch)
        self.assertIn("DR2", batch)

    def test_existing_canonical_labels_take_precedence(self):
        from deepfisik.inference.regression import GraphTransform, physical_targets
        expected = physical_targets(self.graph, "cpu", SPEC)
        both = self.graph.clone()
        both.AP1 = self.torch.tensor([.8])
        both.DR1 = self.torch.tensor([8.])
        both.AP = self.torch.tensor([.9])
        both.DR = self.torch.tensor([9.])
        transformed = GraphTransform(SPEC)(both)
        self.torch.testing.assert_close(physical_targets(transformed, "cpu", SPEC), expected)

    def test_unlabeled_transform_and_missing_labels_error(self):
        from deepfisik.inference.regression import GraphTransform, physical_targets
        unlabeled = self.graph.clone()
        for name in ("AP2", "DR2", "RD", "LF", "DC"):
            delattr(unlabeled, name)
        transformed = GraphTransform(SPEC)(unlabeled)
        self.assertNotIn("AP2", transformed)
        self.assertNotIn("DR2", transformed)
        with self.assertRaisesRegex(ValueError, "missing"):
            physical_targets(transformed, "cpu", SPEC)

    def test_transform_does_not_mutate_cached_data(self):
        from deepfisik.inference.regression import GraphTransform
        before = self.graph.x.clone()
        first, second = GraphTransform(SPEC)(self.graph), GraphTransform(SPEC)(self.graph)
        self.torch.testing.assert_close(self.graph.x, before)
        self.torch.testing.assert_close(first.x, second.x)
        self.torch.testing.assert_close(first.x[:, :2].max(0).values, self.torch.ones(2))

    def test_loss_includes_dc_and_backpropagates_to_it(self):
        from deepfisik.losses.regression import MultiMSE
        y = [self.torch.ones(3, 1) for _ in range(5)]
        pred = [self.torch.zeros_like(v, requires_grad=True) for v in y]
        losses = MultiMSE(len(SPEC.targets))(y, pred)
        self.assertEqual(len(losses), 6)
        self.assertEqual(losses[-1].item(), 5.)
        losses[-1].backward()
        self.assertTrue((pred[4].grad != 0).all())
        with self.assertRaises(ValueError):
            MultiMSE(len(SPEC.targets))(y[:4], pred[:4])

    def test_ig_completeness_and_mode_restoration(self):
        import torch
        from torch_geometric.nn import global_mean_pool
        from deepfisik.inference.regression import integrated_gradients

        class LinearGraph(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.arange(1., 26.).reshape(5, 5))

            def forward(self, x, edge_index, edge_attr, batch_index, device, return_embeddings=False):
                z = torch.cat((global_mean_pool(x, batch_index),
                               global_mean_pool(edge_attr, batch_index[edge_index[0]])), dim=1)
                raw = z @ self.weight
                out = (x, edge_attr, z, *raw.split(1, dim=1))
                return out + (z,) if return_embeddings else out

        model = LinearGraph().train()
        model.spec = SPEC
        out = integrated_gradients(model, self.graph, "cpu", .1, [0., 0., 0.], [0., 0.], steps=8)
        self.assertEqual(out["node_attributions"].shape, (5, 4, 3))
        self.assertLess(abs(out["completeness_residual"]).max(), 1e-4)
        self.assertTrue(model.training)
        self.assertIsNone(model.weight.grad)


if __name__ == "__main__":
    unittest.main()
