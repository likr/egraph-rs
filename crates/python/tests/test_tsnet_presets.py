from __future__ import annotations

import inspect
import unittest
from collections.abc import Callable
from typing import Any

import egraph as eg
import numpy as np
import numpy.typing as npt


def _make_grid(rows: int, cols: int) -> eg.Graph:
    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, u + 1))
            if r + 1 < rows:
                edges.append((u, u + cols))
    return eg.Graph.from_edges(rows * cols, edges, directed=False, sanitize=True)


def _seeded_coords(n: int, seed: int = 42, scale: float = 1.0) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    return rng.uniform(-scale, scale, size=(n, 2)).astype(np.float64)


def _to_float_array(coords: npt.NDArray[np.float64], dt: eg.Dtype) -> npt.NDArray[np.floating[Any]]:
    if dt == eg.Dtype.Float32:
        return coords.astype(np.float32)
    return coords.astype(np.float64)


class TestTsNetPresets(unittest.TestCase):
    def assert_no_panic_raises(
        self,
        expected: tuple[type[BaseException], ...],
        fn: Callable[[], Any],
    ) -> None:
        with self.assertRaises(expected) as ctx:
            fn()
        self.assertNotIn("PanicException", type(ctx.exception).__name__)

    def test_tsnet_presets_interpolation_default_and_effective_lr(self) -> None:
        g = _make_grid(4, 4)
        init_coords = _seeded_coords(16, seed=23, scale=1.0)

        # 1. from_graph_row_normalized aligned defaults (w2=0.5, max_2hop_per_node=256, TwoStepRandomWalk)
        rn_params = inspect.signature(eg.TsNetSolver.from_graph_row_normalized).parameters
        self.assertEqual(rn_params["w2"].default, 0.5)
        self.assertEqual(rn_params["max_2hop_per_node"].default, 256)
        self.assertIsNone(rn_params["mode"].default)

        g_hub = eg.Graph.from_edges(
            24,
            [(0, i) for i in range(1, 13)] + [(i, i + 12) for i in range(1, 12)],
            directed=False,
            sanitize=True,
        )
        hub_coords = _seeded_coords(24, seed=7, scale=1.0)
        s_rn_def = eg.TsNetSolver.from_graph_row_normalized(
            g_hub, max_2hop_per_node=3, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42
        )
        s_rn_exp = eg.TsNetSolver.from_graph_row_normalized(
            g_hub,
            w2=0.5,
            max_2hop_per_node=3,
            mode=eg.TwoHopSamplingMode.TwoStepRandomWalk,
            backend=eg.TsNetBackend.Exact,
            stage_iterations=(2, 2, 2),
            seed=42,
        )
        l_def = eg.Layout2d.from_coords(hub_coords)
        l_exp = eg.Layout2d.from_coords(hub_coords)
        s_rn_def.run(l_def)
        s_rn_exp.run(l_exp)
        np.testing.assert_array_equal(l_def.coords(copy=True), l_exp.coords(copy=True))

        # 2. interpolation_order=None must preserve Bilinear (1) rather than forcing Cubic (3)
        probs = eg.graph_12hop_row_normalized_probabilities(g, seed=42)
        stages_1 = [eg.TsNetStage(2)]
        pairs_interp: list[tuple[eg.TsNetSolver, eg.TsNetSolver, eg.TsNetSolver]] = [
            (
                eg.TsNetSolver.pure_2hop(
                    g, backend=eg.TsNetBackend.FitFft, interpolation_order=None, stage_iterations=(2, 2, 2), seed=42
                ),
                eg.TsNetSolver.pure_2hop(
                    g, backend=eg.TsNetBackend.FitFft, interpolation_order=eg.InterpolationOrder.Bilinear, stage_iterations=(2, 2, 2), seed=42
                ),
                eg.TsNetSolver.pure_2hop(
                    g, backend=eg.TsNetBackend.FitFft, interpolation_order=eg.InterpolationOrder.Cubic, stage_iterations=(2, 2, 2), seed=42
                ),
            ),
            (
                eg.TsNetSolver.from_probabilities_with_stages(
                    probs, stages_1, backend=eg.TsNetBackend.FitFft, interpolation_order=None, seed=42
                ),
                eg.TsNetSolver.from_probabilities_with_stages(
                    probs, stages_1, backend=eg.TsNetBackend.FitFft, interpolation_order=1, seed=42
                ),
                eg.TsNetSolver.from_probabilities_with_stages(
                    probs, stages_1, backend=eg.TsNetBackend.FitFft, interpolation_order=3, seed=42
                ),
            ),
            (
                eg.TsNetSolver.from_probabilities_with_conformal(
                    probs, stages_1, backend=eg.TsNetBackend.FitFft, interpolation_order=None, seed=42
                ),
                eg.TsNetSolver.from_probabilities_with_conformal(
                    probs, stages_1, backend=eg.TsNetBackend.FitFft, interpolation_order=1, seed=42
                ),
                eg.TsNetSolver.from_probabilities_with_conformal(
                    probs, stages_1, backend=eg.TsNetBackend.FitFft, interpolation_order=3, seed=42
                ),
            ),
        ]
        for s_none, s_bilin, s_cubic in pairs_interp:
            l_n = eg.Layout2d.from_coords(init_coords)
            l_b = eg.Layout2d.from_coords(init_coords)
            l_c = eg.Layout2d.from_coords(init_coords)
            s_none.run(l_n)
            s_bilin.run(l_b)
            s_cubic.run(l_c)
            np.testing.assert_array_equal(l_n.coords(copy=True), l_b.coords(copy=True))
            self.assertFalse(np.allclose(l_n.coords(copy=True), l_c.coords(copy=True)))
        l_fit_n = eg.Layout2d.from_coords(init_coords)
        l_fit_b = eg.Layout2d.from_coords(init_coords)
        eg.TsNetSolver.pure_2hop(
            g, backend=eg.TsNetBackend.FitFft, interpolation_order=None, stage_iterations=(2, 2, 2), seed=42
        ).run(l_fit_n)
        eg.TsNetSolver.pure_2hop(
            g, backend=eg.TsNetBackend.FitFft, interpolation_order=eg.InterpolationOrder.Bilinear, stage_iterations=(2, 2, 2), seed=42
        ).run(l_fit_b)
        np.testing.assert_array_equal(l_fit_n.coords(copy=True), l_fit_b.coords(copy=True))

        # 3. Presets (rn_tsnet, graph_tsne, l_tsnet) preserve preset defaults & current_effective_lr
        k_l, perp_l = eg.l_tsnet_knn_params(g.num_nodes)
        s_pure_lr = eg.TsNetSolver.pure_2hop(
            g,
            backend=eg.TsNetBackend.Exact,
            learning_rate=eg.tsnet_linear_lr(g.num_nodes),
            seed=42,
        )
        s_rn_preset = eg.TsNetSolver.rn_tsnet(g, backend=eg.TsNetBackend.Exact, seed=42)
        s_gts_preset = eg.TsNetSolver.graph_tsne(g, backend=eg.TsNetBackend.Exact, seed=42)
        s_l_preset = eg.TsNetSolver.l_tsnet(
            g, k=k_l, uniform_perplexity=perp_l, backend=eg.TsNetBackend.Exact, seed=42
        )

        self.assertEqual(s_rn_preset.total_iterations, 1000)
        self.assertEqual(s_gts_preset.total_iterations, 1000)
        self.assertEqual(s_l_preset.total_iterations, 500)
        self.assertTrue(s_l_preset.adaptive_gains)
        self.assertFalse(s_rn_preset.adaptive_gains)
        self.assertAlmostEqual(s_rn_preset.current_effective_lr, s_pure_lr.current_effective_lr / 25.0, places=12)
        self.assertAlmostEqual(s_gts_preset.current_effective_lr, s_pure_lr.current_effective_lr / 25.0, places=12)
        self.assertAlmostEqual(s_l_preset.current_effective_lr, 200.0, places=12)
        s_l_large = eg.TsNetSolver.l_tsnet(_make_grid(10, 10), backend=eg.TsNetBackend.Exact, seed=42)
        self.assertAlmostEqual(s_l_large.current_effective_lr, 200.0, places=12)

        # Verify graph_tsne matches explicit w2=0.0, max_2hop=0, lr_warmup_steps=25, max_step_norm=2.0
        s_gts_fast = eg.TsNetSolver.graph_tsne(
            g, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42
        )
        s_gts_manual = eg.TsNetSolver.from_graph_row_normalized(
            g,
            w2=0.0,
            max_2hop_per_node=0,
            backend=eg.TsNetBackend.Exact,
            learning_rate=eg.tsnet_linear_lr(g.num_nodes),
            stage_iterations=(2, 2, 2),
            lr_warmup_steps=25,
            max_step_norm=2.0,
            seed=42,
        )
        l_gf = eg.Layout2d.from_coords(init_coords)
        l_gm = eg.Layout2d.from_coords(init_coords)
        s_gts_fast.run(l_gf)
        s_gts_manual.run(l_gm)
        np.testing.assert_array_equal(l_gf.coords(copy=True), l_gm.coords(copy=True))
        self.assertEqual(s_gts_fast.current_effective_lr, 0.0)

        # Verify l_tsnet preserves jacobi_precondition=False, adaptive_gains=True, learning_rate=200.0, max_step_norm=5.0, and fails fast on oversized k
        l_sig = inspect.signature(eg.TsNetSolver.l_tsnet).parameters
        self.assertEqual(l_sig["max_step_norm"].default, 5.0)
        self.assertIs(l_sig["adaptive_gains"].default, True)
        self.assert_no_panic_raises((eg.InvalidInputError,), lambda: eg.TsNetSolver.l_tsnet(g))
        s_l_def = eg.TsNetSolver.l_tsnet(
            g, k=k_l, uniform_perplexity=perp_l, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2), seed=42
        )
        s_l_jac = eg.TsNetSolver.l_tsnet(
            g,
            k=k_l,
            uniform_perplexity=perp_l,
            backend=eg.TsNetBackend.Exact,
            stage_iterations=(2, 2),
            jacobi_precondition=True,
            seed=42,
        )
        s_l_nogain = eg.TsNetSolver.l_tsnet(
            g,
            k=k_l,
            uniform_perplexity=perp_l,
            backend=eg.TsNetBackend.Exact,
            stage_iterations=(2, 2),
            adaptive_gains=False,
            seed=42,
        )
        l_ld = eg.Layout2d.from_coords(init_coords)
        l_lj = eg.Layout2d.from_coords(init_coords)
        l_lng = eg.Layout2d.from_coords(init_coords)
        s_l_def.run(l_ld)
        s_l_jac.run(l_lj)
        s_l_nogain.run(l_lng)
        self.assertFalse(np.allclose(l_ld.coords(copy=True), l_lj.coords(copy=True)))
        self.assertFalse(np.allclose(l_ld.coords(copy=True), l_lng.coords(copy=True)))
        self.assertEqual(s_l_def.current_effective_lr, 0.0)

        for n_edge in (0, 1, 2):
            g_edge = eg.Graph.from_edges(n_edge, [(0, 1)] if n_edge == 2 else [], directed=False)
            k_e, perp_e = eg.l_tsnet_knn_params(n_edge) if n_edge >= 2 else (1, 1.0)
            s_edge = eg.TsNetSolver.l_tsnet(
                g_edge, k=k_e, uniform_perplexity=perp_e, stage_iterations=(2, 2), seed=42
            )
            l_edge = eg.Layout2d.zeros(n_edge)
            s_edge.run(l_edge)
            self.assertTrue(l_edge.is_all_finite())

        # Manifold2d + rn_tsnet with warmup & max_step_norm + validation errors
        s_m2 = eg.TsNetSolver.rn_tsnet(
            g,
            target=eg.TargetKind.Manifold2d,
            backend=eg.TsNetBackend.Exact,
            w2=0.25,
            max_2hop_per_node=8,
            stage_iterations=(3, 2, 2),
            seed=42,
        )
        ml = eg.ManifoldLayout2d.from_coords(eg.ManifoldKind.HyperbolicPoincare, init_coords * 0.25)
        lr0 = s_m2.current_effective_lr
        s_m2.step(ml)
        lr1 = s_m2.current_effective_lr
        self.assertGreater(lr1, lr0)
        s_m2.run(ml)
        self.assertEqual(s_m2.current_effective_lr, 0.0)
        self.assertTrue(np.all(np.isfinite(ml.coords())))

        # Verify rn_tsnet defaults w2=0.5, max_2hop_per_node=256, max_step_norm=2.0
        # and explicit max_2hop_per_node=None runs uncapped.
        rn_sig = inspect.signature(eg.TsNetSolver.rn_tsnet).parameters
        self.assertEqual(rn_sig["w2"].default, 0.5)
        self.assertEqual(rn_sig["max_2hop_per_node"].default, 256)
        self.assertEqual(rn_sig["max_step_norm"].default, 2.0)
        gt_sig = inspect.signature(eg.TsNetSolver.graph_tsne).parameters
        self.assertEqual(gt_sig["max_step_norm"].default, 2.0)

        hub300_edges = [(0, v) for v in range(1, 301)] + [(v, (v % 300) + 1) for v in range(1, 301)]
        g_hub300 = eg.Graph.from_edges(301, hub300_edges, directed=False, sanitize=True)
        c_hub300 = _seeded_coords(301, seed=13, scale=1.0)
        l_hub_def = eg.Layout2d.from_coords(c_hub300)
        l_hub_256 = eg.Layout2d.from_coords(c_hub300)
        l_hub_32 = eg.Layout2d.from_coords(c_hub300)
        l_hub_uncap = eg.Layout2d.from_coords(c_hub300)
        eg.TsNetSolver.rn_tsnet(g_hub300, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42).run(l_hub_def)
        eg.TsNetSolver.rn_tsnet(
            g_hub300, max_2hop_per_node=256, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42
        ).run(l_hub_256)
        eg.TsNetSolver.rn_tsnet(
            g_hub300, max_2hop_per_node=32, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42
        ).run(l_hub_32)
        eg.TsNetSolver.rn_tsnet(
            g_hub300, max_2hop_per_node=None, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42
        ).run(l_hub_uncap)
        np.testing.assert_array_equal(l_hub_def.coords(copy=True), l_hub_256.coords(copy=True))
        self.assertFalse(np.allclose(l_hub_def.coords(copy=True), l_hub_32.coords(copy=True)))
        self.assertFalse(np.allclose(l_hub_def.coords(copy=True), l_hub_uncap.coords(copy=True)))

        # Verify max_step_norm=None actually disables step cap on rn_tsnet & graph_tsne
        g_star200 = eg.Graph.from_edges(200, [(0, v) for v in range(1, 200)], directed=False, sanitize=True)
        c_star200 = _seeded_coords(200, seed=17, scale=10.0)
        l_rn_cap = eg.Layout2d.from_coords(c_star200)
        l_rn_none = eg.Layout2d.from_coords(c_star200)
        l_rn_ref = eg.Layout2d.from_coords(c_star200)
        eg.TsNetSolver.rn_tsnet(
            g_star200, backend=eg.TsNetBackend.Exact, stage_iterations=(30, 2, 2), seed=42
        ).run(l_rn_cap)
        eg.TsNetSolver.rn_tsnet(
            g_star200,
            backend=eg.TsNetBackend.Exact,
            max_step_norm=None,
            stage_iterations=(30, 2, 2),
            seed=42,
        ).run(l_rn_none)
        eg.TsNetSolver.from_graph_row_normalized(
            g_star200,
            w2=0.5,
            max_2hop_per_node=256,
            backend=eg.TsNetBackend.Exact,
            learning_rate=eg.tsnet_linear_lr(g_star200.num_nodes),
            lr_warmup_steps=25,
            max_step_norm=None,
            stage_iterations=(30, 2, 2),
            seed=42,
        ).run(l_rn_ref)
        np.testing.assert_array_equal(l_rn_none.coords(copy=True), l_rn_ref.coords(copy=True))
        self.assertFalse(np.allclose(l_rn_none.coords(copy=True), l_rn_cap.coords(copy=True)))

        l_gt_cap = eg.Layout2d.from_coords(c_star200)
        l_gt_none = eg.Layout2d.from_coords(c_star200)
        l_gt_ref = eg.Layout2d.from_coords(c_star200)
        eg.TsNetSolver.graph_tsne(
            g_star200, backend=eg.TsNetBackend.Exact, stage_iterations=(30, 2, 2), seed=42
        ).run(l_gt_cap)
        eg.TsNetSolver.graph_tsne(
            g_star200,
            backend=eg.TsNetBackend.Exact,
            max_step_norm=None,
            stage_iterations=(30, 2, 2),
            seed=42,
        ).run(l_gt_none)
        eg.TsNetSolver.from_graph_row_normalized(
            g_star200,
            w2=0.0,
            max_2hop_per_node=0,
            backend=eg.TsNetBackend.Exact,
            learning_rate=eg.tsnet_linear_lr(g_star200.num_nodes),
            lr_warmup_steps=25,
            max_step_norm=None,
            stage_iterations=(30, 2, 2),
            seed=42,
        ).run(l_gt_ref)
        np.testing.assert_array_equal(l_gt_none.coords(copy=True), l_gt_ref.coords(copy=True))
        self.assertFalse(np.allclose(l_gt_none.coords(copy=True), l_gt_cap.coords(copy=True)))

        self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetSolver.rn_tsnet(g, w2=-0.1))
        self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetSolver.rn_tsnet(g, max_step_norm=0.0))
        self.assert_no_panic_raises(
            (ValueError,),
            lambda: eg.TsNetSolver.l_tsnet(
                g, k=k_l, uniform_perplexity=perp_l, stage_iterations=(2, 2, 2)
            ),
        )

    def test_tsnet_solver_jacobi_precondition_star_hub(self) -> None:
        n = 20
        star = eg.Graph.from_edges(n, [(0, v) for v in range(1, n)], directed=False, sanitize=True)
        init_coords = _seeded_coords(n, seed=19, scale=0.5)
        init_coords[0] = [1.0, 0.0]
        init_coords -= init_coords.mean(axis=0, keepdims=True)

        knn = eg.build_pure_2hop_knn(star).knn
        perps = eg.compute_nodewise_2hop_perplexities(star)
        probs = eg.graph_row_normalized_probabilities(star)

        for dt in (eg.Dtype.Float64, eg.Dtype.Float32):
            common: dict[str, Any] = {
                "backend": eg.TsNetBackend.Exact,
                "stage_iterations": (4, 2, 2),
                "seed": 42,
                "dtype": dt,
            }

            def _mk_pure(jp: bool, cfg: dict[str, Any] = common) -> eg.TsNetSolver:
                return eg.TsNetSolver.pure_2hop(star, jacobi_precondition=jp, **cfg)

            def _mk_knn(jp: bool, cfg: dict[str, Any] = common) -> eg.TsNetSolver:
                return eg.TsNetSolver.from_knn(knn, perps, jacobi_precondition=jp, **cfg)

            def _mk_probs(jp: bool, cfg: dict[str, Any] = common) -> eg.TsNetSolver:
                return eg.TsNetSolver.from_probabilities(probs, jacobi_precondition=jp, **cfg)

            def _mk_bfs(jp: bool, cfg: dict[str, Any] = common) -> eg.TsNetSolver:
                return eg.TsNetSolver.from_graph_partial_bfs(
                    star, k=8, uniform_perplexity=6.0, jacobi_precondition=jp, **cfg
                )

            def _mk_rn(jp: bool, cfg: dict[str, Any] = common) -> eg.TsNetSolver:
                return eg.TsNetSolver.from_graph_row_normalized(
                    star, w2=0.0, jacobi_precondition=jp, **cfg
                )

            ctors: list[tuple[str, Callable[[bool], eg.TsNetSolver]]] = [
                ("pure_2hop", _mk_pure),
                ("from_knn", _mk_knn),
                ("from_probabilities", _mk_probs),
                ("from_graph_partial_bfs", _mk_bfs),
                ("from_graph_row_normalized", _mk_rn),
            ]
            for name, make_solver in ctors:
                s_on = make_solver(True)
                s_off = make_solver(False)
                l_on = eg.Layout2d.from_coords(_to_float_array(init_coords, dt))
                l_off = eg.Layout2d.from_coords(_to_float_array(init_coords, dt))
                self.assertEqual(s_on.run(l_on), eg.SolverStatus.Completed, msg=name)
                self.assertEqual(s_off.run(l_off), eg.SolverStatus.Completed, msg=name)
                self.assertTrue(l_on.is_all_finite(), msg=name)
                self.assertTrue(l_off.is_all_finite(), msg=name)
                coords_on = l_on.coords(copy=True)
                coords_off = l_off.coords(copy=True)
                self.assertFalse(
                    np.allclose(coords_on, coords_off, atol=1e-6, rtol=1e-6),
                    msg=f"{name} ({dt}): expected jacobi_precondition=True vs False to differ on star hub",
                )
                r_hub_on = float(np.hypot(coords_on[0, 0], coords_on[0, 1]))
                r_hub_off = float(np.hypot(coords_off[0, 0], coords_off[0, 1]))
                self.assertLess(
                    r_hub_on,
                    r_hub_off,
                    msg=f"{name} ({dt}): expected jacobi_precondition=True to reduce hub overshoot ({r_hub_on} >= {r_hub_off})",
                )

        # Non-bool values must raise TypeError cleanly without PanicException
        bad_values: tuple[Any, ...] = (1, 0, "true", None)
        for bad_val in bad_values:

            def _call_pure(val: Any = bad_val) -> eg.TsNetSolver:
                return eg.TsNetSolver.pure_2hop(star, jacobi_precondition=val)

            def _call_rn(val: Any = bad_val) -> eg.TsNetSolver:
                return eg.TsNetSolver.from_graph_row_normalized(star, jacobi_precondition=val)

            self.assert_no_panic_raises((TypeError,), _call_pure)
            self.assert_no_panic_raises((TypeError,), _call_rn)

    def test_l_tsnet_momentum_override_takes_effect(self) -> None:
        g = _make_grid(4, 4)
        init_coords = _seeded_coords(16, seed=42)

        k_l, perp_l = eg.l_tsnet_knn_params(g.num_nodes)
        s_default = eg.TsNetSolver.l_tsnet(
            g, k=k_l, uniform_perplexity=perp_l, backend=eg.TsNetBackend.Exact, stage_iterations=(5, 5), seed=42
        )
        s_override = eg.TsNetSolver.l_tsnet(
            g,
            k=k_l,
            uniform_perplexity=perp_l,
            backend=eg.TsNetBackend.Exact,
            stage_iterations=(5, 5),
            momentum=0.1,
            seed=42,
        )
        l_def = eg.Layout2d.from_coords(init_coords)
        l_ovr = eg.Layout2d.from_coords(init_coords)
        self.assertEqual(s_default.run(l_def), eg.SolverStatus.Completed)
        self.assertEqual(s_override.run(l_ovr), eg.SolverStatus.Completed)
        c_def = l_def.coords(copy=True)
        c_ovr = l_ovr.coords(copy=True)
        self.assertFalse(np.allclose(c_def, c_ovr, atol=1e-9, rtol=1e-9))

        probs = s_override.to_sparse_probabilities()
        stages = [
            eg.TsNetStage(
                iterations=5,
                exaggeration=12.0,
                lambda_kl=1.0,
                lambda_c=0.1,
                lambda_r=0.0,
                momentum=0.1,
            ),
            eg.TsNetStage(
                iterations=5,
                exaggeration=1.0,
                lambda_kl=1.0,
                lambda_c=0.01,
                lambda_r=0.6,
                momentum=0.1,
            ),
        ]
        s_manual = eg.TsNetSolver.from_probabilities_with_stages(
            probs,
            stages,
            backend=eg.TsNetBackend.Exact,
            learning_rate=200.0,
            jacobi_precondition=False,
            momentum=0.1,
            lr_warmup_steps=0,
            max_step_norm=5.0,
            adaptive_gains=True,
            entropy_kernel=eg.EntropyKernel.InverseSquaredSoftened,
            seed=42,
        )
        l_man = eg.Layout2d.from_coords(init_coords)
        self.assertEqual(s_manual.run(l_man), eg.SolverStatus.Completed)
        np.testing.assert_array_equal(c_ovr, l_man.coords(copy=True))

    def test_plan1a_conformal_and_plan2a_twohop_weighting(self) -> None:
        g = _make_grid(4, 5)
        init_coords = _seeded_coords(g.num_nodes, seed=29, scale=1.0)
        pivots = [0, 4, 10, 15, 19]
        piv_dists = np.vstack([eg.bfs_single_source(g, p) for p in pivots])
        anchor = eg.UnifiedMetricAnchor.from_f64_pivots(g.num_nodes, pivots, piv_dists)

        stages = [
            eg.TsNetStage(4, exaggeration=2.0, lambda_c=0.1, lambda_metric=0.25),
            eg.TsNetStage(4, exaggeration=1.0, lambda_c=0.0, lambda_r=0.5, lambda_metric=0.15),
        ]
        s_conf_fn = eg.TsNetSolver.from_graph_row_normalized_with_conformal(
            g,
            anchor,
            stages=stages,
            w2=0.5,
            max_2hop_per_node=16,
            repulsion_kernel=eg.FieldRepulsionKernel.generalized_cauchy(1.5),
            final_lr_floor=0.25,
            alpha_update_interval=2,
            backend=eg.TsNetBackend.LinearFft,
            seed=42,
        )
        self.assertIsNone(s_conf_fn.probabilities_csr())
        probs_ref = s_conf_fn.to_sparse_probabilities()
        s_conf_csr = eg.TsNetSolver.from_probabilities_with_conformal(
            probs_ref,
            stages,
            metric_anchor=anchor,
            repulsion_kernel=eg.FieldRepulsionKernel.generalized_cauchy(1.5),
            final_lr_floor=0.25,
            alpha_update_interval=2,
            backend=eg.TsNetBackend.LinearFft,
            seed=42,
        )
        l_fn = eg.Layout2d.from_coords(init_coords)
        l_csr = eg.Layout2d.from_coords(init_coords)
        self.assertEqual(s_conf_fn.run(l_fn), eg.SolverStatus.Completed)
        self.assertEqual(s_conf_csr.run(l_csr), eg.SolverStatus.Completed)
        np.testing.assert_allclose(l_fn.coords(copy=True), l_csr.coords(copy=True), atol=1e-12)

        # Optional metric_anchor on from_graph_row_normalized matches default behavior when None
        s_rn_anchor = eg.TsNetSolver.from_graph_row_normalized(
            g,
            w2=0.5,
            max_2hop_per_node=16,
            metric_anchor=anchor,
            backend=eg.TsNetBackend.Exact,
            stage_iterations=(3, 3, 3),
            seed=42,
        )
        l_rna = eg.Layout2d.from_coords(init_coords)
        self.assertEqual(s_rn_anchor.run(l_rna), eg.SolverStatus.Completed)
        self.assertTrue(l_rna.is_all_finite())

        # Fail fast when 1-hop slack tethers are requested on conformal graph constructor
        tether_stages = [eg.TsNetStage(4, coercive_1hop=0.2)]
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.TsNetSolver.from_graph_row_normalized_with_conformal(
                g, anchor, stages=tether_stages
            ),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.TsNetSolver.from_graph_row_normalized_with_conformal(
                g, anchor, stages=stages, stage_iterations=(2, 2)
            ),
        )

        # TwoHopWeightingMode across presets and from_graph_row_normalized
        scoring_members = {
            name for name in dir(eg.TwoHopScoringMode) if not name.startswith("_")
        }
        self.assertEqual(
            scoring_members,
            {"UnnormalizedLogDegree", "AdamicAdar", "Jaccard"},
        )
        self.assertEqual(
            int(eg.TwoHopScoringMode.UnnormalizedLogDegree),
            0,
        )
        for preset in (
            eg.TsNetSolver.rn_tsnet,
            eg.TsNetSolver.rn_tsnet_fast,
            eg.TsNetSolver.rn_tsnet_balanced,
            eg.TsNetSolver.rn_tsnet_drng,
        ):
            s_emp = preset(
                g,
                two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
                backend=eg.TsNetBackend.Exact,
                stage_iterations=(2, 2, 2)
                if preset is not eg.TsNetSolver.rn_tsnet_balanced
                else (2, 2, 2, 2),
                seed=42,
            )
            l_emp = eg.Layout2d.from_coords(init_coords)
            self.assertEqual(s_emp.run(l_emp), eg.SolverStatus.Completed)
            self.assertTrue(l_emp.is_all_finite())


if __name__ == "__main__":
    unittest.main()
