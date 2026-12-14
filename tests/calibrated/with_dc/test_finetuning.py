"""Fine-tuning runtime checks; require PyTorch and PyTorch Geometric."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

AVAILABLE = (importlib.util.find_spec("torch") is not None
             and importlib.util.find_spec("torch_geometric") is not None)


@unittest.skipUnless(AVAILABLE, "PyTorch and PyTorch Geometric are required")
class FinetuningTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_cli_inherits_architecture_and_exposes_cpu_finetuning(self):
        from deepfisik.calibrated.with_dc.scriptPredictInteractionsDC import build_parser
        parser = build_parser()
        fine = parser.parse_args(["finetune", "--data-root", "new", "--out", "run",
                                  "--checkpoint", "old.pt", "--device", "cpu"])
        self.assertIsNone(fine.time_step)
        self.assertFalse(hasattr(fine, "layers"))
        self.assertEqual(fine.learning_rate, 1e-5)
        self.assertEqual(fine.lr_scheduler, "plateau")
        self.assertEqual(fine.patience, 20)
        scratch = parser.parse_args(["train", "--data-root", "new", "--out", "run"])
        self.assertEqual(scratch.learning_rate, 1e-4)
        self.assertEqual(scratch.lr_scheduler, "step")

    def test_actual_gradients_update_all_five_outputs_from_initial_weights(self):
        import torch
        from torch_geometric.data import Data
        from torch_geometric.loader import DataLoader
        from deepfisik.calibrated.with_dc.trainInteractionsDimerComponent import train_testDimerComponent

        class ConstantGraph(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.values = torch.nn.Parameter(torch.zeros(5))

            def forward(self, x, edge_index, edge_attr, batch_index, device,
                        return_embeddings=False):
                raw = self.values.expand(int(batch_index.max().item()) + 1, -1)
                result = (x, edge_attr, raw, *raw.split(1, dim=1))
                return result + (raw,) if return_embeddings else result

        graph = Data(x=torch.ones(2, 3), edge_index=torch.tensor([[0, 1], [1, 0]]),
                     edge_attr=torch.ones(2, 2), AP1=torch.tensor([.1]), DR1=torch.tensor([.2]),
                     RD=torch.tensor([3.]), LF=torch.tensor([.2]), DC=torch.tensor([.01]))
        loader = DataLoader([graph.clone() for _ in range(8)], batch_size=4)
        source = ConstantGraph().requires_grad_(False)
        before = source.values.detach().clone()

        def forbidden_constructor(**kwargs):
            raise AssertionError("A new randomly initialized model must not replace initial_model")

        model, history = train_testDimerComponent(
            "cpu", loader, loader, forbidden_constructor, .1, {}, self.root, "unit",
            initial_model=source, learning_rate=.01, weight_decay=0., n_epochs=3,
            min_acc=0., lr_scheduler="none")
        self.assertTrue((model.values.detach() > before).all())
        self.assertTrue(model.values.requires_grad)
        initial = json.loads((self.root / "initial_validation_metrics.json").read_text())
        self.assertLess(history.validation_loss.min(), initial["validation_loss"])
        self.assertEqual(len([c for c in history if c.startswith("train_") and c.endswith("_mse_scaled")]), 5)
        self.assertTrue((history.learning_rate == .01).all())

    def test_degrading_epochs_restore_initial_weights_and_plateau_uses_validation(self):
        import torch
        from deepfisik.calibrated.with_dc import trainInteractionsDimerComponent as trainer
        model = torch.nn.Linear(1, 1)
        before = {key: value.detach().clone() for key, value in model.state_dict().items()}

        def degrade(device, loader, net, time_step, optimizer, criterion):
            # An initialized optimizer must not inherit any old momentum/state.
            self.assertEqual(len(optimizer.state), 0)
            with torch.no_grad():
                for parameter in net.parameters():
                    parameter.add_(10)
            return [.01] * 6

        with patch.object(trainer, "train", side_effect=degrade), \
             patch.object(trainer, "test", side_effect=[[1.] * 6, [2.] * 6, [2.] * 6]):
            selected, history = trainer.train_testDimerComponent(
                "cpu", [], [], None, .1, {}, self.root, "unit", initial_model=model,
                learning_rate=1e-3, n_epochs=2, min_acc=0., lr_scheduler="plateau",
                lr_patience=0, lr_factor=.5, min_lr=1e-7)
        for key, value in selected.state_dict().items():
            torch.testing.assert_close(value, before[key])
        checkpoint = torch.load(self.root / "best_checkpoint.pt", weights_only=True)
        self.assertEqual(checkpoint["epoch"], -1)
        self.assertEqual(checkpoint["selection_source"], "initial_checkpoint")
        self.assertEqual(history.learning_rate.tolist(), [1e-3, 5e-4])
        self.assertEqual(history.next_learning_rate.tolist(), [5e-4, 2.5e-4])


if __name__ == "__main__":
    unittest.main()
