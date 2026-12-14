"""Processed-file selection and identity tests, independent of PyTorch."""
from pathlib import Path
import tempfile
import unittest

from deepfisik.calibrated.common.regressionDatasetFiles import (discover_graph_files, dataset_sample_ids,
                                    dataset_file_manifest, check_file_manifest, saved_source_rows)


class FileSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        for name in ("data_10.pt", "data_2.pt", "data_0.pt", "data_test_12.pt",
                     "data_test_2.pt", "data_test_0.pt", "data_bad.pt", "pre_transform.pt"):
            (self.folder / name).write_bytes(b"placeholder")

    def test_training_excludes_test_files_and_sorts_numerically(self):
        self.assertEqual(discover_graph_files(self.folder), ["data_0.pt", "data_2.pt", "data_10.pt"])

    def test_test_files_sort_numerically(self):
        self.assertEqual(discover_graph_files(self.folder, test=True),
                         ["data_test_0.pt", "data_test_2.pt", "data_test_12.pt"])

    def test_shuffle_is_deterministic_and_limit_is_applied(self):
        a = discover_graph_files(self.folder, shuffle=True, seed=7, max_samples=2)
        b = discover_graph_files(self.folder, shuffle=True, seed=7, max_samples=2)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 2)
        with self.assertRaises(ValueError):
            discover_graph_files(self.folder, max_samples=0)

    def test_ambiguous_numeric_ids_rejected(self):
        (self.folder / "data_02.pt").touch()
        with self.assertRaisesRegex(ValueError, "Duplicate numeric"):
            discover_graph_files(self.folder)

    def test_missing_graphs_and_wrong_directory_rejected(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                discover_graph_files(empty)
        with self.assertRaises(FileNotFoundError):
            discover_graph_files(self.folder / "not_a_directory")

    def test_file_ids_do_not_collide_between_train_and_test(self):
        class ExampleDataset:
            def sample_id(inner, index):
                return str(self.folder / ["data_0.pt", "data_test_0.pt"][index])
        ids = dataset_sample_ids(ExampleDataset(), self.folder, [0, 1])
        self.assertEqual(len(set(ids)), 2)
        self.assertTrue(ids[0].endswith("data_0.pt"))
        self.assertTrue(ids[1].endswith("data_test_0.pt"))

    def test_restore_selected_files_before_and_after_an_unselected_file_is_added(self):
        class Source(list):
            @property
            def processed_file_names(self):
                return list(self)

        first = Source(["data_2.pt", "data_8.pt", "data_9.pt"])
        second = Source(["data_1.pt", "data_6.pt", "data_7.pt"])
        saved = {"dataset_files": [
            {"files": [{"file_name": "data_9.pt"}, {"file_name": "data_2.pt"}]},
            {"files": [{"file_name": "data_6.pt"}]},
        ]}
        self.assertEqual(saved_source_rows([first, second], saved), [2, 0, 4])
        first.insert(0, "data_0.pt")
        self.assertEqual(saved_source_rows([first, second], saved), [3, 1, 5])
        second.remove("data_6.pt")
        with self.assertRaisesRegex(ValueError, "missing"):
            saved_source_rows([first, second], saved)
        self.assertEqual(saved_source_rows([first], {"selected_rows": [1]}), [1])
        self.assertIsNone(saved_source_rows([first], {}))

    def test_split_manifest_detects_changed_order_or_files(self):
        class ExampleDataset:
            def file_manifest(inner):
                return [{"file_name": n, "size_bytes": (self.folder / n).stat().st_size,
                         "mtime_ns": (self.folder / n).stat().st_mtime_ns}
                        for n in discover_graph_files(self.folder)]
        data = ExampleDataset()
        manifest = {"dataset_files": dataset_file_manifest(data)}
        check_file_manifest(data, manifest)
        (self.folder / "data_2.pt").write_bytes(b"different contents")
        with self.assertRaisesRegex(ValueError, "files/order changed"):
            check_file_manifest(data, manifest)


if __name__ == "__main__":
    unittest.main()
