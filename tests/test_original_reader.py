from pathlib import Path
import tempfile
import unittest

import torch
from torch_geometric.data import Data

from deepfisik.original.reader import SMI
from deepfisik.original.dataset import OligomerDataset
from deepfisik.original.graphs import GraphConfig


class ReaderTest(unittest.TestCase):
    def test_processed_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "class"
            folder = root / "processed"
            folder.mkdir(parents=True)
            graph = dict(x=torch.randn(2, 3), edge_index=torch.tensor([[0], [1]]),
                         edge_attr=torch.randn(1, 4))
            for i in (12, 2):
                torch.save(graph, folder / f"data_{i}.pt")
            torch.save(Data(**graph), folder / "data_test_4.pt")
            reader = SMI(root)
            self.assertEqual(len(reader), 2)
            self.assertTrue(reader.sample_id(0).endswith("data_2.pt"))
            self.assertTrue(torch.equal(reader[0].x, graph["x"]))
            self.assertEqual(len(SMI(root, test=True)), 1)
            self.assertIsInstance(SMI(root, test=True)[0], Data)
            sources = [dict(root=root, class_index=3)]
            dataset = OligomerDataset(sources, GraphConfig(), processed=True)
            self.assertTrue(torch.equal(dataset[0].edge_attr, graph["edge_attr"]))
            self.assertEqual(dataset[0].oligoLabel.item(), 3)
            # Both legacy and oligomer-size targets stay on disk. Class is
            # assigned by the source, even if a saved label disagrees.
            for keys in [("AP1","DR1"), ("AP2","DR2","AP3","DR3","AP4","DR4")]:
                labels = {k:torch.tensor([0.2]) for k in (*keys, "DC", "RD", "LF")}
                for cls in (dict, Data):
                    path = folder / "data_2.pt"
                    torch.save(cls(**graph, **labels, oligoLabel=torch.tensor([1])), path)
                    before = path.read_bytes()
                    view = dataset[0]
                    self.assertEqual(set(view.to_dict()), {"x","edge_index","edge_attr","oligoLabel"})
                    self.assertEqual(view.oligoLabel.item(), 3)
                    self.assertEqual(set(reader[0].to_dict()), set(view.to_dict()))
                    self.assertEqual(reader[0].oligoLabel.item(), 1)
                    self.assertEqual(before, path.read_bytes())
            self.assertTrue(dataset.sample_id(0).endswith("raw/graph_2.csv"))
            torch.save(dict(graph, edge_attr=torch.randn(1, 3)), folder / "data_2.pt")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                dataset[0]
            (folder / "data_2.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                dataset[0]
            (root.parent / "graph_summary").mkdir()
            (root.parent / "graph_summary/preprocessing.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Preprocessing mismatch"):
                OligomerDataset(sources, GraphConfig(), processed=True)
