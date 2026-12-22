"""Tests for PivotMdsReport, integer pivot builders, AMG Generalized Davidson, IbUmap hub damping, and conformal TsNet."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import numpy.typing as npt

import egraph


def _grid_graph(rows: int, cols: int) -> egraph.Graph:
    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, u + 1))
            if r + 1 < rows:
                edges.append((u, u + cols))
    return egraph.Graph.from_edges(rows * cols, edges, directed=False)


def _pivot_hop_distances(
    graph: egraph.Graph, pivots: list[int]
) -> npt.NDArray[np.float64]:
    n = graph.num_nodes
    mat = np.full((len(pivots), n), np.inf, dtype=np.float64)
    for k, p in enumerate(pivots):
        mat[k, :] = egraph.bfs_single_source(graph, p)
    return mat


class TestPivotMdsAndOrtmannFromPivots(unittest.TestCase):
    def test_pivot_mds_from_pivot_distances_integer_dtypes_and_report(self) -> None:
        g = _grid_graph(5, 6)
        pivots = [0, 5, 14, 24, 29]
        d_f64 = _pivot_hop_distances(g, pivots)
        d_u32 = np.where(np.isfinite(d_f64), d_f64, np.iinfo(np.uint32).max).astype(np.uint32)
        d_u16 = np.where(np.isfinite(d_f64), d_f64, np.iinfo(np.uint16).max).astype(np.uint16)
        d_u8 = np.where(np.isfinite(d_f64), d_f64, np.iinfo(np.uint8).max).astype(np.uint8)

        layout_f64, rep_f64 = egraph.PivotMds.from_pivot_distances(
            d_f64, target_std=1.0, seed=42
        ).generate_with_report()
        assert isinstance(layout_f64, egraph.Layout2d)
        self.assertGreater(rep_f64.embeddability_2d, 0.5)
        self.assertLessEqual(rep_f64.embeddability_2d, 1.0)
        self.assertAlmostEqual(rep_f64.explained_variance_ratio(2), rep_f64.embeddability_2d)
        self.assertEqual(rep_f64.explained_variance_ratio(0), 0.0)
        self.assertGreater(len(rep_f64.eigenvalues), 0)
        self.assertIn("embeddability_2d", rep_f64.to_dict())

        for d_int in (d_u32, d_u16, d_u8):
            layout_i, rep_i = egraph.PivotMds.from_pivot_distances(
                d_int, target_std=1.0, seed=42
            ).generate_with_report()
            assert isinstance(layout_i, egraph.Layout2d)
            np.testing.assert_allclose(layout_i.coords(), layout_f64.coords(), atol=1e-10)
            np.testing.assert_allclose(rep_i.eigenvalues, rep_f64.eigenvalues, atol=1e-10)

        # Graph-mode generate_with_report matches explicit pivots.
        layout_g, rep_g = egraph.PivotMds(g, pivots=pivots, seed=42).generate_with_report()
        assert isinstance(layout_g, egraph.Layout2d)
        np.testing.assert_allclose(layout_g.coords(), layout_f64.coords(), atol=1e-10)
        np.testing.assert_allclose(rep_g.eigenvalues, rep_f64.eigenvalues, atol=1e-10)

    def test_ortmann_sparse_stress_from_pivots_all_dtypes(self) -> None:
        g = _grid_graph(4, 5)
        pivots = [0, 4, 10, 15, 19]
        d_f64 = _pivot_hop_distances(g, pivots)
        d_u32 = d_f64.astype(np.uint32)
        d_u16 = d_f64.astype(np.uint16)
        d_u8 = d_f64.astype(np.uint8)

        base_layout = egraph.Layout2d.init(g.num_nodes, seed=7)
        s_f64 = egraph.SgdSolver.ortmann_sparse_stress_from_pivots(
            g, pivots, d_f64, iterations=15, seed=11
        )
        l_f64 = base_layout.copy()
        self.assertTrue(s_f64.run(l_f64) in (egraph.SolverStatus.Completed, egraph.SolverStatus.Converged))

        for d_int in (d_u32, d_u16, d_u8):
            s_i = egraph.SgdSolver.ortmann_sparse_stress_from_pivots(
                g, pivots, d_int, iterations=15, seed=11
            )
            l_i = base_layout.copy()
            s_i.run(l_i)
            np.testing.assert_allclose(l_i.coords(), l_f64.coords(), atol=1e-11)

        # Also accepts flat 1D buffer and Layout3d target.
        s_3d = egraph.SgdSolver.ortmann_sparse_stress_from_pivots(
            g, pivots, d_u8.ravel(), target=egraph.TargetKind.Layout3d, iterations=5, seed=11
        )
        l_3d = egraph.Layout3d.init(g.num_nodes, seed=7)
        s_3d.run(l_3d)
        self.assertTrue(np.all(np.isfinite(l_3d.coords())))

        # Fail fast on duplicate pivots or mismatched column count.
        with self.assertRaises(egraph.InvalidInputError):
            egraph.SgdSolver.ortmann_sparse_stress_from_pivots(g, [0, 0], d_f64[:2])
        with self.assertRaises(egraph.DimensionMismatchError):
            egraph.SgdSolver.ortmann_sparse_stress_from_pivots(g, pivots, d_f64[:, :-1])


class TestAmgGeneralizedDavidson(unittest.TestCase):
    def test_smallest_sym_laplacian_eigenpairs_amg(self) -> None:
        g = _grid_graph(8, 8)
        lambdas, vecs, inv_sqrt_deg, used_dense = egraph.smallest_sym_laplacian_eigenpairs_amg(
            g, 4, tol=1e-5, max_iterations=50, seed=42
        )
        self.assertEqual(lambdas.shape, (4,))
        self.assertEqual(vecs.shape, (g.num_nodes, 4))
        self.assertEqual(inv_sqrt_deg.shape, (g.num_nodes,))
        self.assertIsInstance(used_dense, bool)
        self.assertTrue(np.all(np.diff(lambdas) >= -1e-6))
        self.assertTrue(np.all(lambdas > 0.0))

        # Verify against dense Jacobi eigenvalues on the same graph.
        l_sym, _ = egraph.symmetric_normalized_laplacian(g)
        ref_vals, _ = egraph.symmetric_eigen_jacobi(l_sym.to_dense())
        ref_nontrivial = ref_vals[1:5]
        np.testing.assert_allclose(lambdas, ref_nontrivial, rtol=1e-3, atol=1e-4)

        # Verify shift=0.0 (T70.3) and AmgCyclePolicy.AlternatingKCycle (T55) succeed cleanly.
        lams_zero, vecs_zero, _, _ = egraph.smallest_sym_laplacian_eigenpairs_amg(
            g,
            4,
            shift=0.0,
            tol=1e-5,
            max_iterations=50,
            seed=42,
            cycle_policy=egraph.AmgCyclePolicy.AlternatingKCycle,
        )
        self.assertEqual(vecs_zero.shape, (g.num_nodes, 4))
        np.testing.assert_allclose(lams_zero, ref_nontrivial, rtol=1e-3, atol=1e-4)

        # Fail fast on negative shift or invalid tol.
        with self.assertRaises(egraph.InvalidInputError):
            egraph.smallest_sym_laplacian_eigenpairs_amg(g, 2, shift=-1.0)
        with self.assertRaises(egraph.InvalidInputError):
            egraph.smallest_sym_laplacian_eigenpairs_amg(g, 2, tol=0.0)


class TestIbUmapHubDamping(unittest.TestCase):
    def test_hub_damping_modes_and_eta_accessor(self) -> None:
        # Star-plus-cycle graph with a distinct high-degree hub at node 0.
        edges = [(0, i) for i in range(1, 15)] + [(i, i + 1) for i in range(1, 14)] + [(14, 1)]
        g = egraph.Graph.from_edges(15, edges, directed=False)
        probs = egraph.graph_12hop_row_normalized_probabilities(g, max_2hop_per_node=16)

        mode_none = egraph.IbUmapHubDamping.none()
        mode_med = egraph.IbUmapHubDamping.median_row_sum()
        mode_pow = egraph.IbUmapHubDamping.inverse_degree_power(0.5)
        custom_eta = np.linspace(0.25, 1.0, g.num_nodes, dtype=np.float64)
        mode_exp = egraph.IbUmapHubDamping.explicit(custom_eta)

        self.assertEqual(mode_none.kind, "none")
        self.assertEqual(mode_med.kind, "median_row_sum")
        self.assertEqual(mode_pow.exponent, 0.5)
        assert mode_exp.hub_eta is not None
        np.testing.assert_allclose(mode_exp.hub_eta, custom_eta)

        s_none = egraph.IbUmapSolver.from_fuzzy_set(
            probs,
            backend=egraph.FieldRepulsionBackend.Exact,
            iterations=5,
            hub_damping_mode=mode_none,
            repulsive_eps=0.1,
        )
        np.testing.assert_allclose(s_none.hub_eta, np.ones(g.num_nodes))

        s_med = egraph.IbUmapSolver.from_fuzzy_set(
            probs,
            backend=egraph.FieldRepulsionBackend.Exact,
            iterations=5,
            hub_damping_mode=mode_med,
            normalize_attraction_by_median_row_sum=True,
        )
        self.assertLessEqual(float(s_med.hub_eta[0]), 1.0)
        self.assertTrue(np.all((s_med.hub_eta > 0.0) & (s_med.hub_eta <= 1.0)))

        s_exp = egraph.IbUmapSolver.from_fuzzy_set(
            probs,
            backend=egraph.FieldRepulsionBackend.Exact,
            iterations=5,
            hub_eta=custom_eta,
        )
        np.testing.assert_allclose(s_exp.hub_eta, custom_eta)

        layout = egraph.Layout2d.init(g.num_nodes, seed=42)
        self.assertTrue(s_med.run(layout) in (egraph.SolverStatus.Completed, egraph.SolverStatus.Converged))
        self.assertTrue(np.all(np.isfinite(layout.coords())))

        # Fail fast on conflicting hub_damping / hub_damping_mode / hub_eta and invalid repulsive_eps.
        with self.assertRaises(egraph.InvalidInputError):
            egraph.IbUmapSolver.from_fuzzy_set(
                probs, hub_damping_mode=mode_med, hub_eta=custom_eta
            )
        with self.assertRaises(egraph.InvalidInputError):
            egraph.IbUmapSolver.from_fuzzy_set(
                probs, hub_damping=False, hub_damping_mode=mode_med
            )
        with self.assertRaises(egraph.InvalidInputError):
            egraph.IbUmapSolver.from_fuzzy_set(probs, repulsive_eps=0.0)
        with self.assertRaises(egraph.InvalidInputError):
            egraph.IbUmapHubDamping.inverse_degree_power(-0.5)


class TestConformalTsNet(unittest.TestCase):
    def test_tether_anchor_kernels_and_conformal_solver(self) -> None:
        g = _grid_graph(4, 5)
        probs = egraph.graph_12hop_row_normalized_probabilities(g, max_2hop_per_node=16)

        tether_bin = egraph.extract_1hop_tether_weights(g, probs, degree_exponent=0.0)
        tether_deg = egraph.extract_1hop_tether_weights(g, probs, degree_exponent=2.0)
        self.assertEqual(tether_bin.dtype, np.float32)
        self.assertEqual(tether_bin.shape, (probs.nnz,))
        self.assertTrue(np.all((tether_bin == 0.0) | (tether_bin == 1.0)))
        self.assertTrue(np.all((tether_deg >= 0.0) & (tether_deg <= 1.0)))
        self.assertGreater(float(tether_bin.sum()), float(tether_deg.sum()))

        pivots = [0, 4, 10, 15, 19]
        d_f64 = _pivot_hop_distances(g, pivots)
        d_u16 = d_f64.astype(np.uint16)
        d_u8 = d_f64.astype(np.uint8)

        w_rel = egraph.MetricAnchorWeighting.relative_long_range_gated(0.25, 2.0)
        self.assertEqual(w_rel.kind, "relative_long_range_gated")
        self.assertEqual(w_rel.median_frac, 0.25)
        self.assertEqual(w_rel.power, 2.0)

        a_u16 = egraph.UnifiedMetricAnchor.from_hop_pivots(
            g.num_nodes, pivots, d_u16, num_anchor_pivots=4, weighting=w_rel
        )
        a_u8 = egraph.UnifiedMetricAnchor.from_hop_pivots(
            g.num_nodes, pivots, d_u8, num_anchor_pivots=4, weighting=w_rel
        )
        a_f64 = egraph.UnifiedMetricAnchor.from_f64_pivots(
            g.num_nodes, pivots, d_f64, num_anchor_pivots=4, weighting=w_rel
        )
        self.assertEqual(a_u16.num_nodes, g.num_nodes)
        self.assertEqual(len(a_u16.pivots), 4)
        np.testing.assert_allclose(a_u16.weights, a_u8.weights, atol=1e-6)
        np.testing.assert_allclose(a_u16.weights, a_f64.weights, atol=1e-6)

        emb = np.column_stack([np.arange(g.num_nodes, dtype=np.float64), np.zeros(g.num_nodes)])
        a_emb = egraph.UnifiedMetricAnchor.from_embedding_pivots(emb, pivots, num_anchor_pivots=3)
        self.assertEqual(len(a_emb.pivots), 3)
        self.assertGreater(a_emb.active_fraction, 0.0)

        stage = egraph.TsNetStage(
            8,
            exaggeration=2.0,
            lambda_kl=1.0,
            lambda_c=0.0,
            lambda_metric=0.25,
            coercive_1hop=0.5,
            spring_1hop=0.1,
            spring_deadzone=0.2,
        )
        self.assertEqual(stage.lambda_metric, 0.25)
        self.assertEqual(stage.coercive_1hop, 0.5)
        self.assertEqual(stage.spring_1hop, 0.1)
        self.assertEqual(stage.spring_deadzone, 0.2)

        for kernel in (
            egraph.FieldRepulsionKernel.cauchy(),
            egraph.FieldRepulsionKernel.generalized_cauchy(1.5),
            egraph.FieldRepulsionKernel.screened_cauchy(0.35, min_screen=2.0),
        ):
            solver = egraph.TsNetSolver.from_probabilities_with_conformal(
                probs,
                [stage],
                edge_tether=tether_deg,
                metric_anchor=a_u16,
                repulsion_kernel=kernel,
                final_lr_floor=0.25,
                alpha_update_interval=2,
                backend=egraph.TsNetBackend.LinearFft,
                seed=42,
            )
            layout = egraph.Layout2d.init(g.num_nodes, seed=42)
            status = solver.run(layout)
            self.assertIn(status, (egraph.SolverStatus.Completed, egraph.SolverStatus.Converged))
            self.assertTrue(np.all(np.isfinite(layout.coords())))

        # Fail fast on missing edge_tether, missing metric_anchor, and unsupported backend/kernel.
        with self.assertRaises(egraph.InvalidInputError):
            egraph.TsNetSolver.from_probabilities_with_conformal(
                probs, [stage], metric_anchor=a_u16, backend=egraph.TsNetBackend.Exact
            )
        with self.assertRaises(egraph.InvalidInputError):
            egraph.TsNetSolver.from_probabilities_with_conformal(
                probs, [stage], edge_tether=tether_deg, backend=egraph.TsNetBackend.Exact
            )
        with self.assertRaises(egraph.UnsupportedOperationError):
            egraph.TsNetSolver.from_probabilities_with_conformal(
                probs,
                [egraph.TsNetStage(4)],
                repulsion_kernel=egraph.FieldRepulsionKernel.generalized_cauchy(1.5),
                backend=egraph.TsNetBackend.BarnesHut,
            )
        with self.assertRaises(TypeError):
            bad_f64: Any = d_f64
            egraph.UnifiedMetricAnchor.from_hop_pivots(g.num_nodes, pivots, bad_f64)


class TestAdversarialInputsAndSentinels(unittest.TestCase):
    def test_single_pass_generators_preserve_row_zero(self) -> None:
        g = egraph.Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)], directed=False)
        pivots = [0, 3]
        rows_f64 = [[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]]
        rows_int = [[0, 1, 2, 3], [3, 2, 1, 0]]

        # Ortmann from_pivots with single-pass generator must match list input exactly.
        base = egraph.Layout2d.init(4, seed=7)
        s_list = egraph.SgdSolver.ortmann_sparse_stress_from_pivots(
            g, pivots, rows_f64, iterations=8, seed=11
        )
        gen_ort: Any = (r for r in rows_f64)
        s_gen = egraph.SgdSolver.ortmann_sparse_stress_from_pivots(
            g, pivots, gen_ort, iterations=8, seed=11
        )
        l_list, l_gen = base.copy(), base.copy()
        s_list.run(l_list)
        s_gen.run(l_gen)
        np.testing.assert_allclose(l_gen.coords(), l_list.coords(), atol=0.0)

        # UnifiedMetricAnchor from_f64_pivots with single-pass generator (and num_anchor_pivots=1)
        # must bind row 0 (not row 1) to pivot 0.
        a_list = egraph.UnifiedMetricAnchor.from_f64_pivots(
            4, pivots, rows_f64, num_anchor_pivots=1
        )
        gen_f64: Any = (r for r in rows_f64)
        a_gen = egraph.UnifiedMetricAnchor.from_f64_pivots(
            4, pivots, gen_f64, num_anchor_pivots=1
        )
        np.testing.assert_allclose(a_gen.pivot_distances, a_list.pivot_distances, atol=0.0)
        np.testing.assert_allclose(a_gen.weights, a_list.weights, atol=0.0)

        # UnifiedMetricAnchor from_hop_pivots with single-pass generator matches list input.
        ah_list = egraph.UnifiedMetricAnchor.from_hop_pivots(4, pivots, rows_int)
        gen_int: Any = (r for r in rows_int)
        ah_gen = egraph.UnifiedMetricAnchor.from_hop_pivots(4, pivots, gen_int)
        np.testing.assert_allclose(ah_gen.weights, ah_list.weights, atol=0.0)

    def test_numpy_bool_and_non_sequence_containers_rejected(self) -> None:
        g = egraph.Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)], directed=False)
        probs = egraph.graph_12hop_row_normalized_probabilities(g)
        stage = egraph.TsNetStage(2)

        # Reject np.bool_ arrays and lists across all new/updated extractors.
        bool_arr: Any = np.ones(probs.nnz, dtype=bool)
        bool_list: Any = [np.bool_(True)] * probs.nnz
        bool_eta: Any = [np.bool_(True)] * 4
        bool_flat: Any = [np.bool_(True)] * 8
        bool_2d: Any = [[np.bool_(False), np.bool_(True), np.bool_(True), np.bool_(True)]]
        with self.assertRaises(TypeError):
            egraph.TsNetSolver.from_probabilities_with_conformal(
                probs, [stage], edge_tether=bool_arr
            )
        with self.assertRaises(TypeError):
            egraph.TsNetSolver.from_probabilities_with_conformal(
                probs, [stage], edge_tether=bool_list
            )
        with self.assertRaises(TypeError):
            egraph.IbUmapSolver.from_fuzzy_set(probs, hub_eta=bool_eta)
        with self.assertRaises(TypeError):
            egraph.SgdSolver.ortmann_sparse_stress_from_pivots(g, [0, 3], bool_flat)
        with self.assertRaises(TypeError):
            egraph.PivotMds.from_pivot_distances(bool_2d)
        with self.assertRaises(TypeError):
            egraph.UnifiedMetricAnchor.from_hop_pivots(4, [0, 3], bool_2d * 2)

        # Reject dict, set, frozenset, and bytes rows in hop & f64 pivot distance extractors.
        bad_rows_list: list[Any] = [
            [{0: 9, 1: 9, 2: 9, 3: 9}, {3: 9, 2: 9, 1: 9, 0: 9}],
            [{0, 1, 2, 3}, {3, 2, 1, 0}],
            [frozenset({0, 1, 2, 3}), frozenset({3, 2, 1, 0})],
            [b"\x00\x01\x02\x03", b"\x03\x02\x01\x00"],
        ]
        for bad_rows in bad_rows_list:
            with self.assertRaises(TypeError):
                egraph.UnifiedMetricAnchor.from_hop_pivots(4, [0, 3], bad_rows)
            with self.assertRaises(TypeError):
                egraph.UnifiedMetricAnchor.from_f64_pivots(4, [0, 3], bad_rows)

    def test_from_f64_pivots_rejects_unsigned_hop_dtypes_and_u8_boundary(self) -> None:
        g = egraph.Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)], directed=False)
        pivots = [0, 3]
        d_u8 = np.array([[0, 1, 254, 255], [255, 254, 1, 0]], dtype=np.uint8)
        d_f64 = np.array([[0.0, 1.0, 254.0, np.inf], [np.inf, 254.0, 1.0, 0.0]], dtype=np.float64)

        unsigned_arrays: list[Any] = [d_u8, d_u8.astype(np.uint16), d_u8.astype(np.uint32), d_u8.ravel()]
        for arr in unsigned_arrays:
            with self.assertRaises(TypeError):
                egraph.UnifiedMetricAnchor.from_f64_pivots(4, pivots, arr)

        # Exact equivalence at u8 254 (valid) vs 255 (u8::MAX unreachable) boundary.
        a_u8 = egraph.UnifiedMetricAnchor.from_hop_pivots(4, pivots, d_u8)
        a_f64 = egraph.UnifiedMetricAnchor.from_f64_pivots(4, pivots, d_f64)
        np.testing.assert_allclose(a_u8.pivot_distances, a_f64.pivot_distances, atol=0.0)
        np.testing.assert_allclose(a_u8.weights, a_f64.weights, atol=0.0)

        l_u8, r_u8 = egraph.PivotMds.from_pivot_distances(d_u8, seed=42).generate_with_report()
        l_f64, r_f64 = egraph.PivotMds.from_pivot_distances(d_f64, seed=42).generate_with_report()
        np.testing.assert_allclose(l_u8.coords(), l_f64.coords(), atol=0.0)
        np.testing.assert_allclose(r_u8.eigenvalues, r_f64.eigenvalues, atol=0.0)

        # Fortran-order & sliced non-contiguous integer arrays (including int16).
        d_f_order = np.asfortranarray(np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int16))
        a_i16 = egraph.UnifiedMetricAnchor.from_hop_pivots(4, pivots, d_f_order)
        a_u32 = egraph.UnifiedMetricAnchor.from_hop_pivots(4, pivots, d_f_order.astype(np.uint32))
        np.testing.assert_allclose(a_i16.weights, a_u32.weights, atol=0.0)

        # Eager validation at PivotMds.from_pivot_distances construction time.
        with self.assertRaises(egraph.InvalidInputError):
            egraph.PivotMds.from_pivot_distances(np.zeros((0, 4), dtype=np.float64))
        with self.assertRaises(egraph.NonFiniteValueError):
            egraph.PivotMds.from_pivot_distances(np.array([[0.0, np.nan, 1.0, 2.0]]))
        with self.assertRaises(egraph.InvalidInputError):
            egraph.PivotMds.from_pivot_distances(np.array([[0.0, -1.0, 1.0, 2.0]]))

        # Boundary graphs for AMG Davidson (n=0, n=1, edgeless).
        for n_nodes in (0, 1, 5):
            g_empty = egraph.Graph.from_edges(n_nodes, [], directed=False)
            lams, vecs, inv_d, _ = egraph.smallest_sym_laplacian_eigenpairs_amg(g_empty, 3, seed=42)
            self.assertEqual(inv_d.shape, (n_nodes,))
            self.assertEqual(vecs.shape[0], n_nodes)
            self.assertTrue(np.all(np.isfinite(lams)))
        self.assertEqual(g.num_nodes, 4)


if __name__ == "__main__":
    unittest.main()
