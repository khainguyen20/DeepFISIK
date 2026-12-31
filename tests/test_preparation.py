"""Input validation, graph construction and isolation of simulation labels."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import torch

from deepfisik.commands.prepare import example_path, movie_graphs, prepare
from deepfisik.data.graphs import GraphConfig
from deepfisik.data.groups import regression_groups
from deepfisik.data.processed import load_graph_file, SMI
from deepfisik.data.regression_schema import RegressionSpec
from deepfisik.data.provenance import input_fingerprints
from deepfisik.inference.regression import GraphTransform


class DetectionTables(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "movies.csv"
        self.table = pd.read_csv(example_path("unlabeled")).assign(
            Movie=12, SourceID=201, AP2=.1, DR2=.5, LF=.05, RD=2, DC=1, oligoLabel=1)
        self.out = self.root / "graphs"

    def write(self, *tables):
        pd.concat(tables, ignore_index=True).to_csv(self.csv, index=False)

    def test_graph_ids_group_crops_and_keep_only_requested_targets(self):
        self.write(self.table, self.table.assign(Movie=3), self.table.assign(Movie=88, SourceID=900))
        self.assertEqual(prepare(self.csv, self.out, "dimer"), 3)
        info = json.loads((self.out / "dataset.json").read_text())
        self.assertEqual((info["movies"], info["parent_count"]), (3, 2))
        graphs = SMI(self.out, transform=GraphTransform())
        self.assertEqual(regression_groups(graphs), ["201", "201", "900"])
        self.assertEqual(graphs.processed_file_names, ["data_3.pt", "data_12.pt", "data_88.pt"])
        graph = load_graph_file(self.out / "processed/data_3.pt")
        self.assertEqual(set(graph), {"x", "edge_index", "edge_attr", "AP2", "DR2", "LF", "RD"})
        self.assertEqual(graph["x"].shape[1], 3)
        self.assertEqual(graph["edge_attr"].shape[1], 4)
        self.assertAlmostEqual(float(graph["LF"]), .05)

    def test_without_state_ignores_all_labels(self):
        self.write(self.table)
        _, _, labeled = next(movie_graphs(self.csv, GraphConfig(), "dimer"))
        _, _, features = next(movie_graphs(self.csv, GraphConfig()))
        self.assertEqual(set(features), {"x", "edge_index", "edge_attr"})
        for key, value in features.items():
            torch.testing.assert_close(value, labeled[key])

    def test_invalid_second_movie_publishes_no_partial_dataset(self):
        for field, value in [("SourceID", 99), ("LF", .9), ("DR2", -.1), ("AP2", 1.1),
                             ("X", float("inf")), ("Frame", -1), ("Movie", 3.5)]:
            with self.subTest(field=field):
                bad = self.table.assign(Movie=14)
                if field == "Movie":
                    bad[field] = bad[field].astype(float)
                bad.loc[0, field] = value
                self.write(self.table, bad)
                with self.assertRaises(ValueError):
                    prepare(self.csv, self.out, "dimer")
                self.assertFalse(any(self.out.iterdir()))

    def test_mixed_targets_and_wrong_orders_rejected(self):
        for field in ("AP1", "DR1", "AP3", "DR3"):
            self.write(self.table.assign(**{field: .2}))
            with self.assertRaisesRegex(ValueError, "Unexpected kinetic fields"):
                prepare(self.csv, self.out, "dimer")
        with self.assertRaisesRegex(ValueError, "Missing dimer targets"):
            prepare(example_path("unlabeled"), self.out, "dimer")

    def test_repeated_csv_and_overwrite_protection(self):
        self.write(self.table)
        prepare(self.csv, self.out)
        with self.assertRaises(ValueError):
            prepare(self.csv, self.out)
        other = self.root / "other"
        prepare(self.csv, other, "dimer")
        with self.assertRaisesRegex(ValueError, "same input CSV"):
            input_fingerprints([other, self.out])

    def test_examples_share_feature_order_at_all_oligomer_sizes(self):
        for name in ("monomer", "dimer", "trimer", "tetramer"):
            state = None if name == "monomer" else name
            graphs = list(movie_graphs(example_path(name), GraphConfig(), state))
            self.assertEqual(len(graphs), 10)
            for movie, parent, fields in graphs:
                self.assertEqual(movie, parent)
                expected = ("x", "edge_index", "edge_attr")
                self.assertEqual(tuple(fields), expected + (RegressionSpec(name).targets if state else ()))
                self.assertEqual(fields["x"].shape[1], 3)
                self.assertEqual(fields["edge_attr"].shape[1], 4)


if __name__ == "__main__":
    unittest.main()
