from __future__ import annotations

import inspect
import unittest
from collections.abc import Callable
from typing import Any

import egraph as eg
import numpy as np
import numpy.typing as npt


def _make_hub_mesh(n: int) -> eg.Graph:
    edges: list[tuple[int, int]] = []
    for i in range(n):
        for off in (1, 2, 5):
            edges.append((i, (i + off) % n))
    for v in range(1, min(n, 40)):
        edges.append((0, v))
    for v in range(41, min(n, 80)):
        edges.append((40, v))
    return eg.Graph.from_edges(n, edges, directed=False, sanitize=True)


def _seeded_coords(n: int, seed: int = 42, scale: float = 1.0) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    return rng.uniform(-scale, scale, size=(n, 2)).astype(np.float64)


class TestTsNetHopBudgetAndPluggablePolicies(unittest.TestCase):
    def assert_no_panic_raises(
        self,
        expected: tuple[type[BaseException], ...],
        fn: Callable[[], Any],
    ) -> None:
        with self.assertRaises(expected) as ctx:
            fn()
        self.assertNotIn("PanicException", type(ctx.exception).__name__)

    def test_stage_and_solver_signatures_and_validation(self) -> None:
        hb = eg.Hop2Budget.capped(0.25)
        st = eg.TsNetStage(50, learning_rate=120.0, w2=0.1, hop2_budget=hb)
        self.assertEqual(st.iterations, 50)
        self.assertEqual(st.learning_rate, 120.0)
        self.assertEqual(st.w2, 0.1)
        self.assertEqual(st.hop2_budget, hb)

        st_def = eg.TsNetStage(50)
        self.assertIsNone(st_def.learning_rate)
        self.assertIsNone(st_def.w2)
        self.assertIsNone(st_def.hop2_budget)

        for bad_w2 in (-0.1, float("nan"), float("inf")):
            self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetStage(10, w2=bad_w2))
        for bad_hb in (-0.01, 1.0, 1.2, float("nan"), float("inf")):
            self.assert_no_panic_raises((ValueError,), lambda: eg.Hop2Budget.capped(bad_hb))
            self.assert_no_panic_raises((ValueError,), lambda: eg.Hop2Budget.pure(bad_hb))

        for method in (
            eg.TsNetSolver.from_graph_row_normalized,
            eg.TsNetSolver.rn_tsnet,
            eg.TsNetSolver.rn_tsnet_balanced,
            eg.TsNetSolver.rn_tsnet_drng,
        ):
            params = inspect.signature(method).parameters
            self.assertIsNone(params["hop2_budget"].default)
            self.assertIsNone(params["stage_w2"].default)
            self.assertIsNone(params["stage_hop2_budgets"].default)

    def test_tiled_hop_budget_and_annealing_match_explicit_csr(self) -> None:
        n = 256
        edges: list[tuple[int, int]] = []
        for i in range(n):
            for off in range(1, 7):
                edges.append((i, (i + off) % n))
        for v in range(1, 120):
            edges.append((0, v))
        g = eg.Graph.from_edges(n, edges, directed=False, sanitize=True)
        coords = _seeded_coords(n, seed=19, scale=1.0)

        stage_iters = (3, 3, 3, 3)
        stage_w2 = (None, None, 0.15, 0.05)
        stage_caps = (8, 64, 64, 64)

        for make_budget in (eg.Hop2Budget.capped, eg.Hop2Budget.pure):
            stage_budgets = (make_budget(0.45), None, make_budget(0.20), make_budget(0.05))
            s_fac = eg.TsNetSolver.from_graph_row_normalized(
                g,
                w2=0.5,
                max_2hop_per_node=64,
                stage_two_hop_caps=stage_caps,
                hop2_budget=make_budget(0.35),
                stage_w2=stage_w2,
                stage_hop2_budgets=stage_budgets,
                stage_iterations=stage_iters,
                lambda_c_stage3=0.02,
                backend=eg.TsNetBackend.Exact,
                seed=42,
            )
            self.assertGreaterEqual(s_fac.num_undirected_edges, 4096)
            self.assertEqual(s_fac.total_iterations, 12)

            p_stage0 = s_fac.to_stage_sparse_probabilities(0)
            s_csr0 = eg.TsNetSolver.from_probabilities_with_stages(
                p_stage0,
                [eg.TsNetStage(3, exaggeration=4.0, lambda_c=0.1)],
                backend=eg.TsNetBackend.Exact,
                seed=42,
            )
            l_fac = eg.Layout2d.from_coords(coords)
            l_csr0 = eg.Layout2d.from_coords(coords)
            for _ in range(3):
                s_fac.step(l_fac)
                s_csr0.step(l_csr0)
            c_fac0 = l_fac.coords(copy=True)
            c_csr0 = l_csr0.coords(copy=True)
            denom0 = np.maximum(np.maximum(np.abs(c_fac0), np.abs(c_csr0)), 1.0)
            self.assertLess(float(np.max(np.abs(c_fac0 - c_csr0) / denom0)), 1e-11)

            self.assertEqual(s_fac.run(l_fac), eg.SolverStatus.Completed)
            self.assertTrue(l_fac.is_all_finite())

            for stage_idx in range(4):
                s_single_fac = eg.TsNetSolver.from_graph_row_normalized(
                    g,
                    w2=0.5,
                    max_2hop_per_node=64,
                    hop2_budget=make_budget(0.35),
                    stage_w2=(stage_w2[stage_idx],),
                    stage_hop2_budgets=(stage_budgets[stage_idx],),
                    stage_iterations=(2,),
                    exaggeration=4.0 if stage_idx == 0 else 1.0,
                    lambda_c_stage1=0.1 if stage_idx == 0 else 0.0,
                    backend=eg.TsNetBackend.Exact,
                    seed=42,
                )
                p_single = s_single_fac.to_stage_sparse_probabilities(0)
                st_csr = eg.TsNetStage(
                    2,
                    exaggeration=4.0 if stage_idx == 0 else 1.0,
                    lambda_c=0.1 if stage_idx == 0 else 0.0,
                )
                s_single_csr = eg.TsNetSolver.from_probabilities_with_stages(
                    p_single,
                    [st_csr],
                    backend=eg.TsNetBackend.Exact,
                    seed=42,
                )
                l_sf = eg.Layout2d.from_coords(coords)
                l_sc = eg.Layout2d.from_coords(coords)
                s_single_fac.run(l_sf)
                s_single_csr.run(l_sc)
                c_sf = l_sf.coords(copy=True)
                c_sc = l_sc.coords(copy=True)
                denom = np.maximum(np.maximum(np.abs(c_sf), np.abs(c_sc)), 1.0)
                self.assertLess(float(np.max(np.abs(c_sf - c_sc) / denom)), 1e-11)

    def test_rn_tsnet_balanced_drng_and_annealing_options(self) -> None:
        g_small = _make_hub_mesh(24)
        coords_small = _seeded_coords(24, seed=5)

        for iters in ((4,), (3, 3), (3, 3, 4, 2)):
            s = eg.TsNetSolver.rn_tsnet(
                g_small,
                stage_iterations=iters,
                hop2_budget=eg.Hop2Budget.capped(0.4),
                continuous_exag_cosine=True,
                stage3_decay_tether_to_zero=True,
                backend=eg.TsNetBackend.Exact,
                seed=42,
            )
            self.assertEqual(s.total_iterations, sum(iters))
            self.assertTrue(s.continuous_exag_cosine)
            self.assertTrue(s.stage3_decay_tether_to_zero)
            lay = eg.Layout2d.from_coords(coords_small)
            self.assertEqual(s.run(lay), eg.SolverStatus.Completed)
            self.assertTrue(lay.is_all_finite())

        for preset, stage_iters in (
            (eg.TsNetSolver.rn_tsnet_balanced, (3, 3, 3, 3)),
            (eg.TsNetSolver.rn_tsnet_drng, (3, 3, 3)),
        ):
            s_def = preset(g_small, backend=eg.TsNetBackend.Exact, seed=42)
            self.assertEqual(s_def.total_iterations, 1000)
            s_p = preset(
                g_small,
                stage_iterations=stage_iters,
                backend=eg.TsNetBackend.Exact,
                seed=42,
            )
            self.assertEqual(s_p.total_iterations, sum(stage_iters))
            lay = eg.Layout2d.from_coords(coords_small)
            self.assertEqual(s_p.run(lay), eg.SolverStatus.Completed)
            self.assertTrue(lay.is_all_finite())

        self.assert_no_panic_raises(
            (eg.DimensionMismatchError,),
            lambda: eg.TsNetSolver.rn_tsnet_balanced(g_small, stage_iterations=(3, 3, 3)),
        )

        # Explicit w2 and hop2_budget overrides must clear pre-populated preset stage values.
        s_bal_w2 = eg.TsNetSolver.rn_tsnet_balanced(g_small, w2=0.25, backend=eg.TsNetBackend.Exact)
        s_bal_sw2 = eg.TsNetSolver.rn_tsnet_balanced(
            g_small, stage_w2=(0.25, 0.25, 0.25, 0.25), backend=eg.TsNetBackend.Exact
        )
        s_bal_def = eg.TsNetSolver.rn_tsnet_balanced(g_small, backend=eg.TsNetBackend.Exact)
        np.testing.assert_allclose(
            s_bal_w2.to_stage_sparse_probabilities(0).values(),
            s_bal_sw2.to_stage_sparse_probabilities(0).values(),
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            s_bal_w2.to_stage_sparse_probabilities(3).values(),
            s_bal_sw2.to_stage_sparse_probabilities(3).values(),
            rtol=0.0,
            atol=1e-12,
        )
        self.assertFalse(
            np.allclose(
                s_bal_w2.to_stage_sparse_probabilities(0).values(),
                s_bal_def.to_stage_sparse_probabilities(0).values(),
            )
        )

        g_star = eg.Graph.from_edges(
            24, [(0, v) for v in range(1, 24)], directed=False, sanitize=True
        )
        s_bal_star_def = eg.TsNetSolver.rn_tsnet_balanced(g_star, backend=eg.TsNetBackend.Exact)
        s_bal_hb = eg.TsNetSolver.rn_tsnet_balanced(
            g_star, hop2_budget=eg.Hop2Budget.uncapped(), backend=eg.TsNetBackend.Exact
        )
        s_bal_shb = eg.TsNetSolver.rn_tsnet_balanced(
            g_star,
            stage_hop2_budgets=(eg.Hop2Budget.uncapped(),) * 4,
            backend=eg.TsNetBackend.Exact,
        )
        np.testing.assert_allclose(
            s_bal_hb.to_stage_sparse_probabilities(3).values(),
            s_bal_shb.to_stage_sparse_probabilities(3).values(),
            rtol=0.0,
            atol=1e-12,
        )
        self.assertFalse(
            np.allclose(
                s_bal_hb.to_stage_sparse_probabilities(3).values(),
                s_bal_star_def.to_stage_sparse_probabilities(3).values(),
            )
        )

        s_drng_def = eg.TsNetSolver.rn_tsnet_drng(g_small, backend=eg.TsNetBackend.Exact)
        s_drng_w2 = eg.TsNetSolver.rn_tsnet_drng(g_small, w2=0.25, backend=eg.TsNetBackend.Exact)
        s_drng_sw2 = eg.TsNetSolver.rn_tsnet_drng(
            g_small, stage_w2=(0.25, 0.25, 0.25), backend=eg.TsNetBackend.Exact
        )
        np.testing.assert_allclose(
            s_drng_w2.to_stage_sparse_probabilities(0).values(),
            s_drng_sw2.to_stage_sparse_probabilities(0).values(),
            rtol=0.0,
            atol=1e-12,
        )
        self.assertFalse(
            np.allclose(
                s_drng_w2.to_stage_sparse_probabilities(0).values(),
                s_drng_def.to_stage_sparse_probabilities(0).values(),
            )
        )
        s_drng_star_def = eg.TsNetSolver.rn_tsnet_drng(g_star, backend=eg.TsNetBackend.Exact)
        s_drng_hb = eg.TsNetSolver.rn_tsnet_drng(
            g_star, hop2_budget=eg.Hop2Budget.uncapped(), backend=eg.TsNetBackend.Exact
        )
        self.assertFalse(
            np.allclose(
                s_drng_hb.to_stage_sparse_probabilities(0).values(),
                s_drng_star_def.to_stage_sparse_probabilities(0).values(),
            )
        )

        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.TsNetSolver.rn_tsnet_balanced(g_small, w2=0.0, backend=eg.TsNetBackend.Exact),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.TsNetSolver.rn_tsnet_drng(g_small, w2=0.0, backend=eg.TsNetBackend.Exact),
        )
        for preset_fn in (eg.TsNetSolver.rn_tsnet_balanced, eg.TsNetSolver.rn_tsnet_drng):
            s_1hop = preset_fn(
                g_small,
                w2=0.0,
                hop2_budget=eg.Hop2Budget.uncapped(),
                backend=eg.TsNetBackend.Exact,
            )
            p_1hop = s_1hop.to_stage_sparse_probabilities(0)
            self.assertEqual(p_1hop.nnz, 2 * g_small.num_edges)

        # Scored affinity mode (Adamic-Adar + endpoint sym norm) via exact CSR path
        s_scored = eg.TsNetSolver.rn_tsnet(
            g_small,
            one_hop_weighting=eg.OneHopWeightingMode.endpoint_sym_norm(0.5),
            two_hop_scoring=eg.TwoHopScoringMode.AdamicAdar,
            use_2hop_path_scores=True,
            stage_iterations=(2, 2, 2),
            backend=eg.TsNetBackend.Exact,
            seed=42,
        )
        lay_sc = eg.Layout2d.from_coords(coords_small)
        self.assertEqual(s_scored.run(lay_sc), eg.SolverStatus.Completed)
        self.assertTrue(lay_sc.is_all_finite())

        # Step vs run parity across stage annealing boundaries with FitFft + explicit policies
        n_large = 512
        g_large = _make_hub_mesh(n_large)
        coords_large = _seeded_coords(n_large, seed=42)
        kwargs: dict[str, Any] = {
            "w2": 0.5,
            "max_2hop_per_node": 32,
            "hop2_budget": eg.Hop2Budget.pure(0.4),
            "stage_iterations": (3, 3, 3, 3),
            "stage_w2": (None, None, 0.15, 0.05),
            "stage_hop2_budgets": (
                eg.Hop2Budget.pure(0.4),
                eg.Hop2Budget.pure(0.35),
                eg.Hop2Budget.pure(0.15),
                eg.Hop2Budget.pure(0.05),
            ),
            "grid_policy": eg.IbFftGridPolicy.fixed(64, 64),
            "softening_policy": eg.KernelSofteningPolicy.grid_spacing_floor(0.25),
            "backend": eg.TsNetBackend.FitFft,
            "seed": 42,
        }
        s_step = eg.TsNetSolver.rn_tsnet(g_large, **kwargs)
        s_run = eg.TsNetSolver.rn_tsnet(g_large, **kwargs)
        l_step = eg.Layout2d.from_coords(coords_large)
        l_run = eg.Layout2d.from_coords(coords_large)
        for _ in range(12):
            s_step.step(l_step)
        self.assertEqual(s_run.run_steps(l_run, 12), eg.SolverStatus.Completed)
        np.testing.assert_allclose(
            l_step.coords(copy=True), l_run.coords(copy=True), rtol=0.0, atol=1e-12
        )

    def test_pluggable_neighborhood_linalg_refiner_and_metrics(self) -> None:
        g = _make_hub_mesh(32)
        coords = _seeded_coords(32, seed=11)
        lay = eg.Layout2d.from_coords(coords)

        # Row-normalized 1+2-hop, 1+2+3-hop, and Chebyshev DoG reweighting
        p12 = eg.build_row_normalized_12hop_probabilities(
            g,
            w2=0.5,
            hop2_budget=eg.Hop2Budget.capped(0.3),
            one_hop_weighting=eg.OneHopWeightingMode.endpoint_sym_norm(0.25),
            two_hop_scoring=eg.TwoHopScoringMode.Jaccard,
            use_2hop_path_scores=True,
        )
        self.assertEqual(p12.num_nodes, 32)
        self.assertAlmostEqual(float(np.sum(p12.values())), 1.0, places=9)

        p123 = eg.graph_123hop_row_normalized_probabilities(g, w2=0.5, w3=0.15)
        self.assertEqual(p123.num_nodes, 32)
        self.assertAlmostEqual(float(np.sum(p123.values())), 1.0, places=9)

        p_rew = eg.apply_chebyshev_dog_reweighting(g, p12, degree=8, num_probes=8, reweight_beta=0.5)
        self.assertEqual(p_rew.num_nodes, 32)
        self.assertAlmostEqual(float(np.sum(p_rew.values())), 1.0, places=9)

        # LayoutNormalization and degree-penalty edge reweighting
        g_pen = eg.reweight_edges_degree_penalty(g, exponent=0.5)
        self.assertEqual(g_pen.num_nodes, g.num_nodes)
        self.assertEqual(g_pen.nnz, g.nnz)

        lay_norm = lay.copy()
        eg.normalize_layout_2d_with_policy(
            lay_norm, eg.LayoutNormalization.isotropic_std(2.0), seed=42
        )
        self.assertTrue(lay_norm.is_all_finite())

        # TwinDeclutterer with explicit ClearanceIndexKind
        td = eg.TwinDeclutterer(clearance_index=eg.ClearanceIndexKind.KdTree)
        self.assertEqual(td.clearance_index, eg.ClearanceIndexKind.KdTree)
        lay_td = lay.copy()
        td.apply(lay_td)
        self.assertTrue(lay_td.is_all_finite())

        # SpatialIntruderRefiner with explicit TwoHopRefinerStrategy & pure helpers
        self.assertGreaterEqual(eg.default_non_hub_degree_threshold(1000), 1)
        self.assertGreater(eg.estimate_two_hop_work(g), 0)
        self.assertGreaterEqual(eg.default_hub_bridge_degree_cap(1000), 1)
        strat = eg.TwoHopRefinerStrategy.exact_non_hub_csr(16)
        ref = eg.SpatialIntruderRefiner(g, iterations=1, two_hop_strategy=strat, seed=42)
        lay_ref = lay.copy()
        self.assertEqual(ref.run(lay_ref), eg.SolverStatus.Completed)
        self.assertEqual(ref.stats().two_hop_strategy, strat)

        # Pure parameter estimators
        dog_est = eg.estimate_dog_varadhan_params(g)
        self.assertGreater(dog_est.t2, dog_est.t1)
        rhgh_est = eg.estimate_rhgh_topology_params(g)
        self.assertGreater(rhgh_est.gamma, 0.0)
        rhgh_res = eg.compute_pivoted_rhgh_landmarks(
            g, gamma=rhgh_est.gamma, p_exp=rhgh_est.p_exp, num_landmarks=8, num_probes=8
        )
        self.assertAlmostEqual(rhgh_res.stats.gamma, rhgh_est.gamma, places=12)

        # Unified NP1_macro + sampled NP1_macro + sampled dRNG
        np1_macro = eg.neighborhood_preservation_1hop_macro(g, lay)
        snp1_macro = eg.sampled_np1_macro(g, lay, num_samples=32, seed=42)
        sdrng = eg.sampled_degree_relative_neighborhood_preservation(
            g, lay, num_samples=32, seed=42
        )
        self.assertTrue(0.0 <= np1_macro <= 1.0)
        self.assertAlmostEqual(np1_macro, snp1_macro, places=12)
        self.assertTrue(0.0 <= sdrng <= 1.0)
        rep = eg.evaluate_metrics(
            g,
            lay,
            [
                eg.MetricTarget.NeighborhoodPreservation1HopMacro,
                eg.MetricTarget.SampledNp1Macro,
                eg.MetricTarget.SampledDegreeRelativeNeighborhoodPreservation,
            ],
            num_samples=32,
            seed=42,
        )
        self.assertAlmostEqual(rep.neighborhood_preservation_1hop_macro or -1.0, np1_macro, places=12)
        self.assertAlmostEqual(rep.sampled_np1_macro or -1.0, snp1_macro, places=12)
        self.assertAlmostEqual(
            rep.sampled_degree_relative_neighborhood_preservation or -1.0, sdrng, places=12
        )

    def test_python_fail_fast_guards(self) -> None:
        g = _make_hub_mesh(16)
        self.assert_no_panic_raises(
            (eg.DimensionMismatchError,),
            lambda: eg.TsNetSolver.rn_tsnet(g, stage_w2=(0.5, 0.1)),
        )
        self.assert_no_panic_raises(
            (eg.DimensionMismatchError,),
            lambda: eg.TsNetSolver.from_graph_row_normalized(
                g,
                stage_iterations=(2, 2, 2, 2),
                stage_hop2_budgets=(
                    eg.Hop2Budget.capped(0.4),
                    eg.Hop2Budget.capped(0.3),
                    eg.Hop2Budget.capped(0.2),
                ),
            ),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.TsNetSolver.rn_tsnet(g, stage_iterations=()),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.TsNetSolver.rn_tsnet(g, w2=0.0, stage_w2=(None, None, 0.1)),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.TsNetSolver.from_graph_row_normalized(
                g,
                max_2hop_per_node=0,
                stage_hop2_budgets=(None, None, eg.Hop2Budget.capped(0.2)),
            ),
        )
        self.assert_no_panic_raises(
            (TypeError,),
            lambda: eg.TsNetSolver.rn_tsnet(g, stage_w2=(True, 0.2, 0.1)),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.TsNetSolver.rn_tsnet(
                g,
                backend=eg.TsNetBackend.FitFft,
                interpolation_order=eg.InterpolationOrder.Cubic,
                grid_policy=eg.IbFftGridPolicy.fixed(16, 16),
            ),
        )


if __name__ == "__main__":
    unittest.main()
