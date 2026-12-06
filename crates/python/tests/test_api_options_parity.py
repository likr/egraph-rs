from __future__ import annotations

import inspect
import math
import unittest

import egraph as eg
import numpy as np


def _path_graph(n: int = 8) -> eg.Graph:
    edges = [(i, i + 1) for i in range(n - 1)]
    return eg.Graph.from_edges(n, edges, directed=False, sanitize=True)


def _grid_graph(rows: int = 3, cols: int = 3) -> eg.Graph:
    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if r + 1 < rows:
                edges.append((u, (r + 1) * cols + c))
            if c + 1 < cols:
                edges.append((u, r * cols + (c + 1)))
    return eg.Graph.from_edges(rows * cols, edges, directed=False, sanitize=True)


class TestCoreLayoutApiParity(unittest.TestCase):
    def test_csr_graph_parity_methods(self) -> None:
        g = eg.Graph.from_edges(
            5, [(0, 1), (1, 2), (2, 0), (3, 4)], weights=[2.0, 3.0, 4.0, 5.0]
        )
        self.assertEqual(g.nnz, 8)
        self.assertTrue(g.is_weighted)
        self.assertEqual(g.degree(0), 2)
        self.assertEqual(g.degree(3), 1)
        np.testing.assert_array_equal(g.neighbors(0), np.array([1, 2], dtype=np.uint32))

        with self.assertRaises(IndexError):
            g.degree(5)
        with self.assertRaises(IndexError):
            g.neighbors(5)

        g_edge_list = eg.Graph.from_edge_list(
            5, [(0, 1), (1, 2), (2, 0), (3, 4)], weights=[2.0, 3.0, 4.0, 5.0]
        )
        np.testing.assert_array_equal(g_edge_list.indptr(), g.indptr())
        np.testing.assert_array_equal(g_edge_list.indices(), g.indices())

        sub = g.induced_subgraph([0, 1, 2])
        self.assertEqual(sub.num_nodes, 3)
        self.assertEqual(sub.num_edges, 3)

        lcc, orig_ids = g.largest_connected_component()
        self.assertEqual(lcc.num_nodes, 3)
        np.testing.assert_array_equal(orig_ids, np.array([0, 1, 2], dtype=np.uint32))

    def test_layout2d_and_layoutnd_parity_f64_and_f32(self) -> None:
        for dtype_enum in (eg.Dtype.Float64, eg.Dtype.Float32):
            empty = eg.Layout2d.zeros(0, dtype=dtype_enum)
            self.assertTrue(empty.is_empty())

            layout = eg.Layout2d.zeros(4, dtype=dtype_enum)
            self.assertEqual(layout.num_nodes, 4)
            self.assertFalse(layout.is_empty())

            l_init = eg.Layout2d.init(5, seed=42, dtype=dtype_enum)
            self.assertEqual(l_init.num_nodes, 5)
            self.assertEqual(l_init.dtype, dtype_enum)
            self.assertTrue(l_init.is_all_finite())
            copied = l_init.copy_coords()
            self.assertEqual(copied.shape, (5, 2))
            copied[0, 0] = 999.0
            self.assertNotAlmostEqual(l_init.x(0), 999.0)
            layout.set_x(1, 3.5)
            layout.set_y(1, -2.5)
            self.assertAlmostEqual(layout.x(1), 3.5, places=5)
            self.assertAlmostEqual(layout.y(1), -2.5, places=5)
            layout.set_x(0, -1.0)
            layout.set_y(0, 1.0)
            layout.normalize_std(target_std=2.0)
            coords = layout.coords(copy=True)
            self.assertTrue(layout.is_all_finite())
            pooled_std = math.sqrt(
                0.5 * (float(np.var(coords[:, 0])) + float(np.var(coords[:, 1])))
            )
            self.assertAlmostEqual(pooled_std, 2.0, places=4)

            nd = eg.LayoutNd.zeros(4, 3, dtype=dtype_enum)
            self.assertEqual(len(nd), 4)
            self.assertEqual(nd.num_nodes, 4)
            self.assertEqual(nd.dims, 3)
            self.assertEqual(nd.dtype, dtype_enum)
            self.assertFalse(nd.is_empty())
            self.assertTrue(nd.is_all_finite())

            view = nd.coords(copy=False)
            view[2, 1] = 7.25
            np.testing.assert_allclose(nd.coords(copy=True)[2, 1], 7.25, rtol=1e-5)

            np_dtype = np.float64 if dtype_enum == eg.Dtype.Float64 else np.float32
            nd2 = eg.LayoutNd.from_coords(np.ones((3, 5), dtype=np_dtype))
            self.assertEqual(nd2.dims, 5)
            self.assertEqual(nd2.dtype, dtype_enum)

    def test_manifold_layout_and_distances(self) -> None:
        for dtype_enum in (eg.Dtype.Float64, eg.Dtype.Float32):
            hyp = eg.ManifoldLayout2d.hyperbolic_poincare(3, dtype=dtype_enum)
            self.assertEqual(hyp.kind, eg.ManifoldKind.HyperbolicPoincare)
            self.assertEqual(hyp.num_nodes, 3)
            self.assertEqual(hyp.dtype, dtype_enum)
            sph = eg.ManifoldLayout2d.spherical(2, dtype=dtype_enum)
            self.assertEqual(sph.kind, eg.ManifoldKind.Spherical)
            self.assertEqual(sph.num_nodes, 2)
            tor = eg.ManifoldLayout2d.torus_2d(2, dtype=dtype_enum)
            self.assertEqual(tor.kind, eg.ManifoldKind.Torus2d)
            self.assertEqual(tor.num_nodes, 2)

            m = eg.ManifoldLayout2d.zeros(eg.ManifoldKind.HyperbolicPoincare, 3, dtype=dtype_enum)
            m.set_point(0, 0.1, 0.2)
            m.set_point(1, -0.15, 0.25)
            self.assertTrue(m.is_all_finite())
            self.assertAlmostEqual(m.x(0), 0.1, places=5)
            self.assertAlmostEqual(m.y(0), 0.2, places=5)
            vx, vy = m.tangent_delta(0, 1)
            d_before = m.geodesic_distance(0, 1)
            self.assertGreater(d_before, 0.0)
            m.apply_tangent_step(0, 0.5 * vx, 0.5 * vy)
            d_after = m.geodesic_distance(0, 1)
            self.assertLess(d_after, d_before)

        self.assertGreater(eg.poincare_distance(0.0, 0.0, 0.4, 0.0), 0.4)
        self.assertAlmostEqual(
            eg.spherical_distance(0.0, math.pi / 2, math.pi / 2, math.pi / 2),
            math.pi / 2,
            places=6,
        )
        self.assertAlmostEqual(eg.torus_distance(0.05, 0.1, 0.95, 0.1), 0.1, places=6)
        wx, wy = eg.wrap_torus_point(1.25, -0.25)
        self.assertAlmostEqual(wx, 0.25, places=6)
        self.assertAlmostEqual(wy, 0.75, places=6)


class TestDatasetSpatialMetricsApiParity(unittest.TestCase):
    def test_dataset_loader_and_parse_csr_csv(self) -> None:
        karate = eg.load_dataset("karate")
        self.assertEqual(karate.num_nodes, 34)
        self.assertEqual(karate.num_edges, 78)

        with self.assertRaises(ValueError):
            eg.load_dataset("unknown_dataset_xyz")

        parsed = eg.parse_csr_csv("4,3\n0,1\n1,2\n2,3\n")
        self.assertEqual(parsed.num_nodes, 4)
        self.assertEqual(parsed.num_edges, 3)

        parsed_w = eg.parse_csr_csv("3,2\n0,1,2.5\n1, 2, 1.25\n")
        self.assertTrue(parsed_w.is_weighted)
        w_arr = parsed_w.weights()
        assert w_arr is not None
        np.testing.assert_allclose(w_arr, [2.5, 2.5, 1.25, 1.25])
        with self.assertRaises(ValueError):
            eg.parse_csr_csv("3,2\n0,1,2.0\n1,2\n")

    def test_spatial_delaunay_to_csr_and_rectangle_overlaps(self) -> None:
        layout = eg.Layout2d.from_coords([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [0.2, 0.2]])
        d_csr = eg.delaunay_to_csr(layout)
        self.assertEqual(d_csr.num_nodes, 4)
        self.assertGreaterEqual(d_csr.num_edges, 5)

        rects = eg.Layout2d.from_coords([[0.0, 0.0], [0.5, 0.0], [5.0, 5.0]])
        overlaps = eg.rectangle_overlaps(rects, [0.4, 0.4, 0.4], [0.4, 0.4, 0.4])
        np.testing.assert_array_equal(overlaps, np.array([[0, 1]], dtype=np.uint32))

    def test_metrics_parity_functions(self) -> None:
        g = eg.Graph.from_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)])
        layout = eg.Layout2d.from_coords([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])

        crossings = eg.crossing_edges(g, layout)
        self.assertEqual(len(crossings), 1)
        self.assertIn("angle_rad", crossings[0])

        summary = eg.crossing_summary(g, layout)
        self.assertEqual(summary.count, 1)
        assert summary.min_angle_rad is not None
        self.assertGreater(summary.min_angle_rad, 0.0)

        torus_layout = eg.Layout2d.from_coords([[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]])
        torus_crossings = eg.crossing_edges_torus(g, torus_layout)
        self.assertIsInstance(torus_crossings, list)

        gabriel = eg.gabriel_graph_edges(layout)
        rng_edges = eg.relative_neighborhood_edges(layout)
        self.assertEqual(gabriel.ndim, 2)
        self.assertEqual(gabriel.shape[1], 2)
        self.assertEqual(rng_edges.ndim, 2)

        apsp = eg.all_pairs_bfs(g, unit_edge_length=2.0)
        row0 = eg.bfs_single_source(g, 0, unit_edge_length=2.0)
        np.testing.assert_allclose(apsp[0], row0)

        sns = eg.scale_normalized_stress_from_distances(layout, apsp)
        self.assertTrue(math.isfinite(sns))

        iel = eg.ideal_edge_lengths_with_unit(g, layout, unit_edge_length=1.0)
        self.assertGreaterEqual(iel, 0.0)
        m = eg.evaluate_metrics(
            g, layout, [eg.MetricTarget.IdealEdgeLengths], ideal_edge_length=2.0
        )
        self.assertGreater(m["ideal_edge_lengths"], 0.0)

        g_w = eg.Graph.from_edges(2, [(0, 1)], weights=[1.0])
        l_w = eg.Layout2d.from_coords([[0.0, 0.0], [2.5, 0.0]])
        mw = eg.evaluate_metrics(
            g_w, l_w, [eg.MetricTarget.IdealEdgeLengths], ideal_edge_length=2.5
        )
        self.assertAlmostEqual(mw["ideal_edge_lengths"], 0.0, places=12)

        adj = eg.Layout2d.from_coords([[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
        d_len, d_dir = eg.prism_distortion_with_edges(layout, adj, [(0, 1), (1, 2)])
        self.assertTrue(math.isfinite(d_len) and math.isfinite(d_dir))


class TestLinalgNeighborhoodSolverApiParity(unittest.TestCase):
    def test_linalg_and_neighborhood_functions(self) -> None:
        g = _grid_graph(3, 3)

        for dtype_enum in (eg.Dtype.Float64, eg.Dtype.Float32):
            cmds = eg.classical_mds_2d(g, dtype=dtype_enum)
            self.assertEqual(cmds.dtype, dtype_enum)
            self.assertTrue(cmds.is_all_finite())

            rmds = eg.rd_mds(g, dims=3, seed=42, dtype=dtype_enum)
            self.assertEqual(rmds.dims, 3)
            self.assertEqual(rmds.dtype, dtype_enum)

            eg.normalize_layout_2d(cmds, target_std=1.5, seed=42)
            self.assertAlmostEqual(
                float(np.std(cmds.coords(copy=True)[:, 0])), 1.5, places=4
            )

            rep_dist = eg.all_pairs_bfs(g)[:, :4]
            rep_nd = eg.representative_mds(rep_dist, dims=2, dtype=dtype_enum)
            self.assertEqual(rep_nd.num_nodes, 9)
            self.assertEqual(rep_nd.dims, 2)

        res_coords, res_lambdas = eg.compute_resistance_embedding(g, dim=4, seed=42)
        self.assertEqual(res_coords.shape[0], 9)
        self.assertEqual(len(res_lambdas), res_coords.shape[1])

        t_est = eg.estimate_diffusion_time(0.5, 0.25)
        self.assertGreater(t_est, 0.0)
        diff_coords, diff_lambdas = eg.compute_diffusion_embedding(
            g, dim=4, t=t_est, seed=42
        )
        self.assertEqual(diff_coords.shape[0], 9)
        self.assertEqual(len(diff_lambdas), diff_coords.shape[1])

        rng = np.random.default_rng(42)
        pts = rng.normal(size=(24, 16))
        knn = eg.build_rerank_knn(pts, k=5, search_mode=eg.RerankSearchMode.kdtree(6, 4))
        self.assertEqual(knn.num_nodes, 24)

        probs = eg.graph_row_normalized_probabilities(g)
        sym = eg.symmetrize_row_normalized(
            g.num_nodes, g.indptr(), g.indices(), np.ones(g.nnz, dtype=np.float64)
        )
        self.assertEqual(probs.num_nodes, 9)
        self.assertEqual(sym.num_nodes, 9)

        knn_prio = eg.build_gumap_12hop_priority_csr(
            4,
            [0, 1, 2],
            [1, 2, 3],
            [1.0, 1.0, 1.0],
            [0, 1],
            [2, 3],
            [1.8, 1.9],
            tier2_margin=1.1,
        )
        self.assertEqual(knn_prio.num_nodes, 4)
        self.assertGreaterEqual(knn_prio.nnz, 3)

        f1, f2, f3, d_floor = eg.apply_relative_distance_floor(
            [1.0, 2.0], [0.1, 0.2], [0.05, 0.05], min_ratio=0.5
        )
        self.assertGreater(d_floor, 0.0)
        self.assertEqual(len(f1), 2)
        self.assertTrue(np.all(f2 >= d_floor - 1e-12))
        self.assertTrue(np.all(f3 >= d_floor - 1e-12))

    def test_solvers_tsnet_tfdp_ibumap_options_and_getters(self) -> None:
        g = _grid_graph(3, 3)

        for dtype_enum in (eg.Dtype.Float64, eg.Dtype.Float32):
            layout = eg.pivot_mds_init(g, num_pivots=5, seed=42, dtype=dtype_enum)

            tsnet = eg.TsNetSolver.from_graph_partial_bfs(
                g,
                k=4,
                uniform_perplexity=3.0,
                backend=eg.TsNetBackend.FitFft,
                stage_iterations=(2, 2, 2),
                seed=42,
                dtype=dtype_enum,
            )
            self.assertIsNone(tsnet.last_fft_stats())
            tsnet.step(layout)
            stats = tsnet.last_fft_stats()
            assert stats is not None
            self.assertGreaterEqual(stats["total_fft_2d_calls"], 1)

            tfdp = eg.TFdpSolver(
                g,
                backend=eg.FieldRepulsionBackend.IbFft,
                iterations=5,
                interpolation_order=eg.InterpolationOrder.Cubic,
                intervals=16,
                min_grid_dim=32,
                max_grid_dim=128,
                seed=42,
                dtype=dtype_enum,
            )
            self.assertEqual(tfdp.num_edges, g.nnz)
            self.assertEqual(tfdp.total_fft_2d_calls, 0)
            tfdp.step(layout)
            self.assertGreater(tfdp.total_fft_2d_calls, 0)

            ibumap = eg.IbUmapSolver(
                g,
                degree=12,
                coarse_degree=40,
                num_landmarks=8,
                min_degree=1,
                jl_dim=16,
                degree_normalize=True,
                p_exp=0.5,
                eps_psd=1e-4,
                t_coarse=32.0,
                t1=1.0,
                t2=4.0,
                alpha=0.5,
                beta_floor=1e-4,
                backend=eg.FieldRepulsionBackend.IbFft,
                iterations=5,
                interpolation_order=eg.InterpolationOrder.Bilinear,
                intervals=16,
                min_grid_dim=32,
                max_grid_dim=128,
                seed=42,
                dtype=dtype_enum,
            )
            self.assertGreater(ibumap.num_edges, 0)
            self.assertIsNotNone(ibumap.a)
            self.assertIsNotNone(ibumap.b)
            self.assertIsNotNone(ibumap.ab)
            ibumap.step(layout)
            self.assertGreater(ibumap.total_fft_2d_calls, 0)

        # Default explicit degree=40 alignment across DoG APIs and 64/4096 metric defaults
        self.assertEqual(inspect.signature(eg.compute_regularized_dog_varadhan_landmarks).parameters["degree"].default, 40)
        self.assertEqual(inspect.signature(eg.SgdSolver.sparse_barrier_dog).parameters["degree"].default, 40)
        self.assertEqual(inspect.signature(eg.GuMapSolver.from_graph_dog).parameters["degree"].default, 40)
        self.assertEqual(inspect.signature(eg.IbUmapSolver).parameters["degree"].default, 40)

        lm_default = eg.compute_regularized_dog_varadhan_landmarks(g)
        self.assertEqual(lm_default.num_nodes, 9)
        sgd_default = eg.SgdSolver.sparse_barrier_dog(g, min_degree=1, jl_dim=8, iterations=3)
        d_stats = sgd_default.dog_stats()
        assert d_stats is not None
        self.assertGreaterEqual(d_stats["degree"], 40)
        gm_default = eg.GuMapSolver.from_graph_dog(g, min_degree=1, jl_dim=8, iterations=3)
        self.assertEqual(len(gm_default.ab), 2)
        ib_default = eg.IbUmapSolver(
            g, min_degree=1, jl_dim=8, backend=eg.FieldRepulsionBackend.Exact, iterations=3
        )
        self.assertIsNotNone(ib_default.ab)

        l_m = eg.pivot_mds_init(g, num_pivots=5, seed=42)
        ev_def = eg.evaluate_metrics(
            g, l_m, [eg.MetricTarget.SampledScaleNormalizedStress, eg.MetricTarget.SampledCrossingNumber]
        )
        ev_exp = eg.evaluate_metrics(
            g,
            l_m,
            [eg.MetricTarget.SampledScaleNormalizedStress, eg.MetricTarget.SampledCrossingNumber],
            num_pivots=64,
            num_samples=4096,
            seed=42,
        )
        self.assertEqual(ev_def.to_dict(), ev_exp.to_dict())

    def test_config_defaults_and_options_parity(self) -> None:
        expected_defaults: list[tuple[object, dict[str, object]]] = [
            (eg.ArenaOctree3d, {"max_depth": 32, "coincident_dist_sq": 1e-12, "entropy_min_dist": 1e-6, "traversal_stack_cap": 256}),
            (eg.DynamicKdTree, {"leaf_size": 16}),
            (eg.smallest_laplacian_eigenpairs, {"tol": 1e-6, "max_iterations": 500, "subspace_dim": None, "seed": 42, "laplacian_shift": 2.5}),
            (eg.koren_spectral_init, {"tol": 1e-6, "max_iterations": 300}),
            (eg.chebyshev_dog_jl_embedding, {"tail_l1_tol": 1e-12, "tile_cols": 16}),
            (eg.AmgPcgSolver, {"residual_recompute_interval": 50, "stalled_coarsest_sgs_sweeps": 10, "smoother_diag_eps": 1e-30, "jacobi_coarsest_max_sweeps": 120, "jacobi_coarsest_tol": 1e-12}),
            (eg.compute_effective_resistances, {"max_exact_nodes": 512, "exact_jacobi_max_sweeps": 120, "exact_jacobi_tol": 1e-12, "link_resistance_eps": 1e-15}),
            (eg.resistance_curvature_flow, {"torus_deg_cv_threshold": 0.02}),
            (eg.PivotMds, {"tile_nodes": 256}),
            (eg.compute_fuzzy_simplicial_set, {"fuzzy_threshold": 1e-7}),
            (eg.find_ab_params, {"ab_fit_num_samples": 300}),
            (eg.cluster_area_faithfulness, {"max_grid_bins": 1024, "coh_dominance_min": 0.3}),
            (eg.evaluate_metrics, {"proximity_num_sectors": 16, "distance_symmetry_tol": 1e-9}),
            (eg.TsNetSolver, {"min_lambda_sum": 1e-12, "learning_rate": 200.0, "min_total_z": 1e-12, "entropy_min_dist": 1e-12, "quadtree_max_depth": 32, "coincident_dist_sq": 1e-12}),
            (eg.IbUmapSolver, {"max_2hop_per_node": 32, "tier2_margin": 1.1, "min_dist_sq_clamp": 1e-8, "eps_dist": 1e-6, "sigma_iters": 64, "sigma_tolerance": 1e-5, "quadtree_max_depth": 32, "coincident_dist_sq": 1e-12}),
            (eg.GuMapSolver, {"tier2_margin": 1.1, "min_dist_sq_clamp": 1e-8, "repulsive_dist_sq_eps": 1e-4, "grad_clamp": 4.0, "eps_dist": 1e-6}),
            (eg.PacmapGraphSolver, {"adam_beta1": 0.9, "adam_beta2": 0.999, "adam_eps": 1e-7}),
            (eg.SnapTFdpSolver, {"max_attr_step": 0.49, "max_rep_step": 0.5}),
            (eg.ForceAtlas2Solver, {"default_max_displacement_base": 50.0, "coulomb_eps_sq": 1e-6, "min_speed": 1e-4, "overlap_dprime_min": 1e-6, "overlap_repulsion_k": 100.0, "overlap_quadtree_max_depth": 32, "overlap_quadtree_coincident_sq": 1e-12}),
            (eg.LinLogSolver, {"isolated_node_mass": 1e-3, "default_max_displacement_base": 50.0, "coulomb_eps_sq": 1e-6, "min_speed": 1e-4, "max_speed": 10.0, "quadtree_max_depth": 32, "quadtree_coincident_dist_sq": 1e-12}),
            (eg.FruchtermanReingoldSolver, {"coincident_dist_sq": 1e-24, "coincident_perturb_dist": 1e-6, "bh_eps_sq": 1e-12, "gravity_anchor_limit": 16}),
            (eg.YifanHuSolver, {"max_coarsen_levels": 64, "prolongation_jitter_factor": 0.05}),
            (eg.GemSolver, {"min_dist_sq": 1e-12, "min_norm": 1e-18}),
            (eg.MaxentStressSolver, {"collapsed_span_eps": 1e-12, "min_norm_sq_sum": 1e-12}),
            (eg.KamadaKawaiSolver, {"hessian_det_tol": 1e-12, "min_separation": 1e-12, "max_newton_step": 1e6}),
            (eg.StressMajorizationSolver, {"backtrack_alphas": None}),
            (eg.PrismOverlapRemoval, {"min_edge_dist": 1e-9, "min_weight_dist": 1e-6, "inner_majorization_iters": 1, "overlap_weight_boost": 16.0, "ssor_omega": 1.2, "overlap_micro_dist_ratio": 1e-4, "stall_no_improve_streak": 8}),
            (eg.ForbidOverlapRemoval, {"min_edge_dist": 1e-9, "min_target_dist": 1e-6, "sgd2_eps": 0.01}),
            (eg.GTreeOverlapRemoval, {"min_edge_dist": 1e-9, "max_stage2_final_iters": 32}),
            (eg.project_1d, {"violation_tol": 1e-9, "split_lm_tol": 1e-9}),
            (eg.TwinDeclutterer, {"degenerate_diag_eps": 1e-12}),
            (eg.SpatialIntruderRefiner, {"max_weight_ratio": 8100.0, "two_hop_strategy": None}),
            (eg.ClusterRefineSolver, {"geom_eps": 1e-12}),
            (eg.SfcLayout, {"max_order": 15}),
            (eg.GripSolver, {"min_separation_sq_factor": 1e-12, "coincident_sq_factor": 1e-18, "treemap_padding": 0.08}),
            (eg.BackboneSolver, {"weight_tie_eps": 1e-12}),
            (eg.SelLayoutSolver, {"unassigned_entropy_sentinel": 100.0}),
            (eg.GroupInABoxSolver, {"geom_eps": 1e-12}),
            (eg.FdebSolver, {"min_edge_len": 1e-12, "min_seg_dist": 1e-12, "max_spring_alpha_kp": 0.45}),
        ]
        for target, kv in expected_defaults:
            sig = inspect.signature(target)  # type: ignore[arg-type]
            for name, expected in kv.items():
                self.assertIn(name, sig.parameters, f"missing {name} on {target}")
                self.assertEqual(sig.parameters[name].default, expected, f"{target}.{name}")

        td = eg.TwinDeclutterer(degenerate_diag_eps=1e-9)
        self.assertAlmostEqual(td.degenerate_diag_eps, 1e-9)
        self.assertEqual(eg.TwinDeclutterer(degenerate_diag_eps=0.0).degenerate_diag_eps, 0.0)
        with self.assertRaises(ValueError):
            eg.TwinDeclutterer(degenerate_diag_eps=-1.0)
        g = _grid_graph(3, 3)
        sm = eg.StressMajorizationSolver(g, max_iterations=2, backtrack_alphas=[0.5, 0.25])
        self.assertEqual(sm.total_iterations, 2)
        with self.assertRaises(ValueError):
            eg.StressMajorizationSolver(g, backtrack_alphas=[])
        sfc = eg.SfcLayout(g, resolution_order=4, max_order=8)
        self.assertEqual(sfc.num_nodes, 9)
        with self.assertRaises(ValueError):
            eg.SfcLayout(g, resolution_order=9, max_order=8)
        sel = eg.SelLayoutSolver(
            g,
            iterations=2,
            fr_config={"gravity_anchor_limit": 8, "coincident_dist_sq": 1e-20},
            t_fdp_config={"quadtree_max_depth": 16, "coincident_dist_sq": 1e-10},
        )
        self.assertEqual(sel.num_nodes, 9)


if __name__ == "__main__":
    unittest.main()
