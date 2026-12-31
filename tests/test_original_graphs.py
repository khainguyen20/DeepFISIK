from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from deepfisik.original.graphs import GraphConfig, adjacent_edges, build_graph


class GraphTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "graph_0.csv"
        self.table = pd.DataFrame(
            dict(
                Frame=[1, 0, 1, 0, 2, 2],
                X=[2, 0, 4, 1, 40, 1],
                Y=[0, 1, 2, 1, 40, 1],
                Intensity=[0.03, 0.01, 0.01, 0.02, 0.04, 0.1],
            )
        )

    def build(self, df):
        df.to_csv(self.file, index=False)
        return build_graph(self.file, GraphConfig())

    def test_archived_nodes_and_aligned_distances(self):
        x, (src, dst), edge = self.build(self.table)
        ordered = self.table.sort_values("Frame", kind="stable")
        xy = ordered[["X", "Y"]].to_numpy()
        intensity = ordered.Intensity.to_numpy()
        normalized = (intensity - intensity.min()) / np.ptp(intensity)
        np.testing.assert_array_equal(x, np.column_stack((xy, normalized)).astype(np.float32))
        self.assertNotIn(4, dst)
        self.assertTrue((src < dst).all())
        self.assertEqual(len(src), 6)
        expected = np.linalg.norm(xy[dst] - xy[src], axis=1) / (1.5 / 0.081)
        np.testing.assert_allclose(edge[:, 0], expected)
        self.assertEqual(edge.dtype, np.float32)

    def test_constant_intensity_and_pixel_coordinates(self):
        for level in (0.0, 3.0):
            x, _, edge = self.build(self.table.assign(Intensity=level, X=17.0))
            np.testing.assert_equal(x[:, 0], 17)
            np.testing.assert_equal(x[:, 2], 0)
            np.testing.assert_allclose(edge[:, 1], np.exp(-3))
            np.testing.assert_equal(edge[:, 2], 1)
            np.testing.assert_allclose(edge[:, 3], np.exp(-3))

    def test_gaussian_equations_all_peaks(self):
        from deepfisik.original.graphs import intensity_features

        self.assertEqual(GraphConfig().imean, 0.0022)
        for scale in (0.0022, 0.015):
            delta = np.linspace(-13, 13, 521) * scale
            scores = intensity_features(delta, scale)
            peaks = np.arange(-10, 11)
            all_scores = np.exp(-3 * (delta[:, None] - scale * peaks)**2 / scale**2)
            expected = np.column_stack((all_scores[:, :10].max(axis=1), all_scores[:, 10],
                                        all_scores[:, 11:].max(axis=1)))
            np.testing.assert_allclose(scores, expected, atol=1e-15)
        for scale in (0, -0.01, np.nan):
            with self.assertRaises(ValueError):
                GraphConfig(imean=scale)

    def test_edge_direction_and_raw_intensity(self):
        table = self.table.assign(Intensity=np.array([3, 1, 1, 2, 4, 5]) * 0.0022)
        _, (src, dst), edge = self.build(table)
        intensity = table.sort_values("Frame", kind="stable").Intensity.to_numpy()
        delta = intensity[dst] - intensity[src]
        np.testing.assert_allclose(edge[:, 2], np.exp(-3 * (delta / 0.0022)**2))
        np.testing.assert_equal(edge[delta < 0, 1], 1)
        np.testing.assert_equal(edge[delta > 0, 3], 1)

    def test_nearest_union_matches_exhaustive_search(self):
        rng = np.random.default_rng(3)
        xy = rng.normal(size=(21, 2))
        frame = np.repeat([3, 4, 5], [7, 8, 6])
        expected = set()
        for i in range(len(xy)):
            d = np.linalg.norm(xy - xy[i], axis=1)
            for direction in (-1, 1):
                mask = (frame == frame[i] + direction) & (d < 1.9)
                for j in np.flatnonzero(mask)[np.argsort(d[mask])[:3]]:
                    expected.add(tuple(sorted((i, j))))
        actual = adjacent_edges(frame, xy, 1.9)
        np.testing.assert_array_equal(actual.T, sorted(expected))

    def test_missing_frames_and_strict_radius(self):
        xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        np.testing.assert_array_equal(adjacent_edges(np.array([0, 1, 3]), xy, 1.0), [[1], [2]])
        x, i, e = self.build(self.table.assign(Frame=0))
        self.assertEqual(i.shape, (2, 0))
        self.assertEqual(e.shape, (0, 4))

    def test_bad_data(self):
        for frame in (
            self.table.assign(Frame=1.5),
            self.table.assign(X=np.inf),
            self.table.assign(Movie=[1, 2] * 3),
            self.table.drop(columns=["Intensity"]),
        ):
            with self.assertRaises(ValueError):
                self.build(frame)
        with self.assertRaises(ValueError):
            GraphConfig(pixel_size_um=0)
