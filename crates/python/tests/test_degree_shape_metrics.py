from __future__ import annotations

import math
import unittest
from typing import Any

import egraph as eg
import numpy as np


def _brute_force_degree_proximity(
    adj: list[set[int]],
    coords: np.ndarray[Any, Any],
    mode: str,
    constrained: bool,
) -> tuple[list[tuple[int, int]], float]:
    n = len(adj)
    deg = [len(nbrs) for nbrs in adj]
    eps = 1e-12
    candidates: list[tuple[float, int, int]] = []
    for u in range(n):
        for v in range(u + 1, n):
            duv_sq = float(np.sum((coords[u] - coords[v]) ** 2))
            if duv_sq <= 0.0:
                continue
            duv = math.sqrt(duv_sq)
            k_uv = min(deg[u], deg[v])
            witnesses = 0
            for w in range(n):
                if w == u or w == v:
                    continue
                duw_sq = float(np.sum((coords[u] - coords[w]) ** 2))
                dvw_sq = float(np.sum((coords[v] - coords[w]) ** 2))
                if mode == "gg":
                    if duw_sq + dvw_sq <= duv_sq * (1.0 + eps):
                        witnesses += 1
                else:
                    if max(math.sqrt(duw_sq), math.sqrt(dvw_sq)) < duv * (1.0 - eps):
                        witnesses += 1
                if witnesses > k_uv:
                    break
            if witnesses <= k_uv:
                candidates.append((duv_sq, u, v))

    if constrained:
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        cap = list(deg)
        edges: list[tuple[int, int]] = []
        for _, u, v in candidates:
            if cap[u] > 0 and cap[v] > 0:
                edges.append((u, v))
                cap[u] -= 1
                cap[v] -= 1
        edges.sort()
    else:
        edges = [(u, v) for _, u, v in candidates]

    if n == 0:
        return edges, 0.0
    if n == 1:
        return edges, 1.0
    s_adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        s_adj[u].add(v)
        s_adj[v].add(u)
    total = 0.0
    for i in range(n):
        a = adj[i]
        b = s_adj[i]
        if not a and not b:
            total += 1.0
        else:
            total += len(a & b) / len(a | b)
    return edges, total / n


class TestDegreeShapeMetrics(unittest.TestCase):
    def test_eades_2017_shape_metrics_docstrings(self) -> None:
        self.assertIn("S_RNG", eg.relative_neighborhood_preservation.__doc__ or "")
        self.assertIn("Eades", eg.relative_neighborhood_preservation.__doc__ or "")
        self.assertIn("S_GG", eg.gabriel_graph_preservation.__doc__ or "")
        self.assertIn("Eades", eg.gabriel_graph_preservation.__doc__ or "")

    def test_oracle_parity_2d_3d_nd_and_sectors(self) -> None:
        edges_in = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (4, 5), (0, 4)]
        g = eg.Graph.from_edges(7, edges_in, directed=False, sanitize=True)
        adj: list[set[int]] = [set() for _ in range(7)]
        for u, v in edges_in:
            adj[u].add(v)
            adj[v].add(u)

        coords_2d = np.array(
            [
                [0.0, 0.0],
                [1.1, 0.2],
                [0.9, 1.2],
                [-0.1, 1.0],
                [0.4, -0.8],
                [1.3, -1.0],
                [3.5, 3.5],
            ],
            dtype=np.float64,
        )
        for dtype in (eg.Dtype.Float64, eg.Dtype.Float32):
            c_arr = (
                coords_2d.astype(np.float32)
                if dtype == eg.Dtype.Float32
                else coords_2d.astype(np.float64)
            )
            l2 = eg.Layout2d.from_coords(c_arr)
            c_f64 = c_arr.astype(np.float64)

            for sectors in (1, 4, 16):
                for mode, constrained, fn_edges, fn_pres in (
                    (
                        "gg",
                        False,
                        eg.degree_gabriel_graph_edges,
                        eg.degree_gabriel_graph_preservation,
                    ),
                    (
                        "rng",
                        False,
                        eg.degree_relative_neighborhood_edges,
                        eg.degree_relative_neighborhood_preservation,
                    ),
                    (
                        "gg",
                        True,
                        eg.degree_constrained_gabriel_graph_edges,
                        eg.degree_constrained_gabriel_graph_preservation,
                    ),
                    (
                        "rng",
                        True,
                        eg.degree_constrained_relative_neighborhood_edges,
                        eg.degree_constrained_relative_neighborhood_preservation,
                    ),
                ):
                    exp_edges, exp_score = _brute_force_degree_proximity(
                        adj, c_f64, mode, constrained
                    )
                    got_edges = fn_edges(g, l2, proximity_num_sectors=sectors)
                    self.assertEqual(got_edges.dtype, np.uint32)
                    got_list = [(int(r[0]), int(r[1])) for r in got_edges]
                    self.assertEqual(got_list, exp_edges)
                    got_score = fn_pres(g, l2, proximity_num_sectors=sectors)
                    self.assertAlmostEqual(got_score, exp_score, places=12)

        # 3D and N-D parity against oracle
        coords_3d = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.2, 0.3],
                [0.8, 1.1, -0.2],
                [-0.2, 0.9, 0.4],
                [0.5, -0.7, 0.6],
                [1.4, -0.9, 0.1],
                [3.0, 3.0, 3.0],
            ],
            dtype=np.float64,
        )
        l3 = eg.Layout3d.from_coords(coords_3d)
        lnd = eg.LayoutNd.from_coords(coords_3d)
        for layout in (l3, lnd):
            dgg_e = eg.degree_gabriel_graph_edges(g, layout)
            drng_e = eg.degree_relative_neighborhood_edges(g, layout)
            dcgg_e = eg.degree_constrained_gabriel_graph_edges(g, layout)
            dcrng_e = eg.degree_constrained_relative_neighborhood_edges(g, layout)
            self.assertEqual(
                [(int(r[0]), int(r[1])) for r in dgg_e],
                _brute_force_degree_proximity(adj, coords_3d, "gg", False)[0],
            )
            self.assertEqual(
                [(int(r[0]), int(r[1])) for r in drng_e],
                _brute_force_degree_proximity(adj, coords_3d, "rng", False)[0],
            )
            self.assertEqual(
                [(int(r[0]), int(r[1])) for r in dcgg_e],
                _brute_force_degree_proximity(adj, coords_3d, "gg", True)[0],
            )
            self.assertEqual(
                [(int(r[0]), int(r[1])) for r in dcrng_e],
                _brute_force_degree_proximity(adj, coords_3d, "rng", True)[0],
            )

    def test_inclusions_capacity_coincident_and_manifold(self) -> None:
        # Star graph with coincident leaves at u=0,1 (k_uv >= 1 allows witness in dGG)
        g_coinc = eg.Graph.from_edges(4, [(0, 2), (1, 2), (2, 3)], directed=False)
        l_coinc = eg.Layout2d.from_coords([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        dgg_coinc = {
            (int(r[0]), int(r[1])) for r in eg.degree_gabriel_graph_edges(g_coinc, l_coinc)
        }
        self.assertIn((0, 2), dgg_coinc)
        self.assertIn((1, 2), dgg_coinc)

        # Degree capacity constraint & dRNG <= dGG / dcRNG <= dcGG inclusions on distinct points
        g_dense = eg.Graph.from_edges(
            6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (1, 4)], directed=False
        )
        l_dense = eg.Layout2d.from_coords(
            [[0.0, 0.0], [1.0, 0.1], [2.0, 0.0], [0.5, 0.8], [1.5, 0.9], [2.5, 0.8]]
        )
        dgg_e = {(int(r[0]), int(r[1])) for r in eg.degree_gabriel_graph_edges(g_dense, l_dense)}
        drng_e = {
            (int(r[0]), int(r[1]))
            for r in eg.degree_relative_neighborhood_edges(g_dense, l_dense)
        }
        dcgg_e = {
            (int(r[0]), int(r[1]))
            for r in eg.degree_constrained_gabriel_graph_edges(g_dense, l_dense)
        }
        dcrng_e = {
            (int(r[0]), int(r[1]))
            for r in eg.degree_constrained_relative_neighborhood_edges(g_dense, l_dense)
        }
        self.assertTrue(drng_e.issubset(dgg_e))
        self.assertTrue(dcrng_e.issubset(dcgg_e))
        for edges_fn in (
            eg.degree_constrained_gabriel_graph_edges,
            eg.degree_constrained_relative_neighborhood_edges,
        ):
            deg_s = [0] * g_dense.num_nodes
            for r in edges_fn(g_dense, l_dense):
                deg_s[int(r[0])] += 1
                deg_s[int(r[1])] += 1
            for v in range(g_dense.num_nodes):
                self.assertLessEqual(deg_s[v], g_dense.degree(v))

        # Manifold support (Torus2d)
        m_tor = eg.ManifoldLayout2d.from_coords(
            eg.ManifoldKind.Torus2d,
            [[0.1, 0.1], [0.2, 0.1], [0.9, 0.1], [0.5, 0.5], [0.6, 0.5], [0.7, 0.8]],
        )
        score = eg.degree_gabriel_graph_preservation(g_dense, m_tor)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        edges_m = eg.degree_constrained_relative_neighborhood_edges(g_dense, m_tor)
        self.assertEqual(edges_m.ndim, 2)

    def test_evaluate_metrics_report_and_error_cases(self) -> None:
        g = eg.Graph.from_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0)], directed=False)
        l2 = eg.Layout2d.from_coords([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        targets = [
            eg.MetricTarget.DegreeRelativeNeighborhoodPreservation,
            eg.MetricTarget.DegreeGabrielGraphPreservation,
            eg.MetricTarget.DegreeConstrainedRelativeNeighborhoodPreservation,
            eg.MetricTarget.DegreeConstrainedGabrielGraphPreservation,
        ]
        rep = eg.evaluate_metrics(g, l2, targets, proximity_num_sectors=8)
        self.assertEqual(len(rep), 4)
        self.assertEqual(
            rep.degree_relative_neighborhood_preservation,
            eg.degree_relative_neighborhood_preservation(g, l2, proximity_num_sectors=8),
        )
        self.assertEqual(
            rep.degree_gabriel_graph_preservation,
            eg.degree_gabriel_graph_preservation(g, l2, proximity_num_sectors=8),
        )
        self.assertEqual(
            rep.degree_constrained_relative_neighborhood_preservation,
            eg.degree_constrained_relative_neighborhood_preservation(
                g, l2, proximity_num_sectors=8
            ),
        )
        self.assertEqual(
            rep.degree_constrained_gabriel_graph_preservation,
            eg.degree_constrained_gabriel_graph_preservation(g, l2, proximity_num_sectors=8),
        )
        d_full = rep.to_dict(include_none=True)
        self.assertEqual(len(d_full), 62)
        for key in (
            "degree_relative_neighborhood_preservation",
            "degree_gabriel_graph_preservation",
            "degree_constrained_relative_neighborhood_preservation",
            "degree_constrained_gabriel_graph_preservation",
        ):
            self.assertIn(key, rep)
            self.assertIsNotNone(rep[key])

        # Edge cases: N=0, N=1, directed reciprocal edges, invalid sectors/dimension/NaN
        g0 = eg.Graph.from_edges(0, [])
        l0 = eg.Layout2d.zeros(0)
        self.assertEqual(eg.degree_gabriel_graph_preservation(g0, l0), 0.0)
        self.assertEqual(eg.degree_gabriel_graph_edges(g0, l0).shape, (0, 2))

        g1 = eg.Graph.from_edges(1, [])
        l1 = eg.Layout2d.zeros(1)
        self.assertEqual(eg.degree_constrained_relative_neighborhood_preservation(g1, l1), 1.0)
        self.assertEqual(eg.degree_constrained_relative_neighborhood_edges(g1, l1).shape, (0, 2))

        g_dir = eg.Graph.from_edges(2, [(0, 1), (1, 0)], directed=True, sanitize=True)
        l_dir = eg.Layout2d.from_coords([[0.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(eg.degree_gabriel_graph_preservation(g_dir, l_dir), 1.0)

        with self.assertRaises(ValueError):
            eg.degree_gabriel_graph_preservation(g, l2, proximity_num_sectors=0)
        with self.assertRaises(ValueError):
            eg.degree_relative_neighborhood_edges(g, eg.Layout2d.zeros(3))
        l_nan = eg.Layout2d.zeros(4)
        l_nan.coords(copy=False)[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            eg.degree_constrained_gabriel_graph_preservation(g, l_nan)


if __name__ == "__main__":
    unittest.main()
