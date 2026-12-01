from __future__ import annotations

import inspect
import math
import unittest
from typing import Any, Callable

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


class TestTsNetAndSgdSolvers(unittest.TestCase):
    def assert_no_panic_raises(
        self,
        expected: tuple[type[BaseException], ...],
        fn: Callable[[], Any],
    ) -> None:
        with self.assertRaises(expected) as ctx:
            fn()
        self.assertNotIn("PanicException", type(ctx.exception).__name__)

    def test_tsnet_solver_all_backends_step_vs_run_and_zero_copy(self) -> None:
        g = _make_grid(4, 4)
        init_coords = _seeded_coords(16, seed=11, scale=1.0)

        for backend in (
            eg.TsNetBackend.FitFft,
            eg.TsNetBackend.LinearFft,
            eg.TsNetBackend.BarnesHut,
            eg.TsNetBackend.Exact,
        ):
            for dt, np_dtype in ((eg.Dtype.Float64, np.float64), (eg.Dtype.Float32, np.float32)):
                kwargs: dict[str, Any] = dict(
                    backend=backend,
                    stage_iterations=(4, 4, 4),
                    seed=42,
                    dtype=dt,
                )
                s_run = eg.TsNetSolver.pure_2hop(g, **kwargs)
                s_step = eg.TsNetSolver.pure_2hop(g, **kwargs)
                self.assertEqual(s_run.status, eg.SolverStatus.Initialized)
                self.assertEqual(s_run.iteration, 0)
                self.assertEqual(s_run.total_iterations, 12)
                self.assertFalse(s_run.is_finished)
                self.assertEqual(s_run.dtype, dt)

                l_run = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
                l_step = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
                view_run = l_run.coords(copy=False)

                st = s_run.run(l_run)
                self.assertEqual(st, eg.SolverStatus.Completed)
                self.assertTrue(s_run.is_finished)
                self.assertEqual(s_run.iteration, 12)
                if backend in (eg.TsNetBackend.FitFft, eg.TsNetBackend.LinearFft):
                    self.assertGreater(s_run.total_fft_2d_calls, 0)
                else:
                    self.assertEqual(s_run.total_fft_2d_calls, 0)

                self.assertEqual(s_step.run_steps(l_step, 5), eg.SolverStatus.Running)
                self.assertEqual(s_step.iteration, 5)
                while not s_step.is_finished:
                    s_step.step(l_step)
                self.assertEqual(s_step.status, eg.SolverStatus.Completed)
                self.assertEqual(s_step.iteration, 12)

                # Zero-copy view must reflect mutated coordinates without reallocation
                self.assertIs(view_run.base, l_run)
                np.testing.assert_array_equal(view_run, l_run.coords(copy=True))
                np.testing.assert_array_equal(l_run.coords(copy=True), l_step.coords(copy=True))

        # Verify default learning_rate=None, jacobi_precondition=True, stage_iterations=None across all TsNetSolver constructors
        for ctor in (
            eg.TsNetSolver,
            eg.TsNetSolver.pure_2hop,
            eg.TsNetSolver.from_knn,
            eg.TsNetSolver.from_probabilities,
            eg.TsNetSolver.from_graph_partial_bfs,
            eg.TsNetSolver.from_graph_row_normalized,
        ):
            params = inspect.signature(ctor).parameters
            self.assertIsNone(params["learning_rate"].default)
            self.assertIs(params["jacobi_precondition"].default, True)
            self.assertIsNone(params["stage_iterations"].default)

        # Verify TsNetSolver(g) __new__ matches pure_2hop and stage_iterations overrides across all constructors
        knn = eg.build_pure_2hop_knn(g).knn
        perps = eg.compute_nodewise_2hop_perplexities(g)
        probs = eg.compute_knn_probabilities(knn, perps)
        for dt, np_dtype in ((eg.Dtype.Float64, np.float64), (eg.Dtype.Float32, np.float32)):
            s_new_def = eg.TsNetSolver(g, dtype=dt)
            s_pure_def = eg.TsNetSolver.pure_2hop(g, dtype=dt)
            self.assertEqual(s_new_def.total_iterations, s_pure_def.total_iterations)
            l_new = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
            l_pure = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
            s_new_def.step(l_new)
            s_pure_def.step(l_pure)
            np.testing.assert_array_equal(l_new.coords(copy=True), l_pure.coords(copy=True))

            si_tuple = (2, 3, 2)
            si_list = [2, 3, 2]
            stage_pairs: list[tuple[eg.TsNetSolver, eg.TsNetSolver]] = [
                (
                    eg.TsNetSolver(g, backend=eg.TsNetBackend.Exact, stage_iterations=si_tuple, dtype=dt),
                    eg.TsNetSolver.pure_2hop(
                        g, backend=eg.TsNetBackend.Exact, stage_iterations=si_list, dtype=dt
                    ),
                ),
                (
                    eg.TsNetSolver.pure_2hop(
                        g, backend=eg.TsNetBackend.Exact, stage_iterations=si_tuple, dtype=dt
                    ),
                    eg.TsNetSolver.pure_2hop(
                        g, backend=eg.TsNetBackend.Exact, stage_iterations=si_list, dtype=dt
                    ),
                ),
                (
                    eg.TsNetSolver.from_knn(
                        knn, perps, backend=eg.TsNetBackend.Exact, stage_iterations=si_tuple, dtype=dt
                    ),
                    eg.TsNetSolver.from_knn(
                        knn, perps, backend=eg.TsNetBackend.Exact, stage_iterations=si_list, dtype=dt
                    ),
                ),
                (
                    eg.TsNetSolver.from_probabilities(
                        probs, backend=eg.TsNetBackend.Exact, stage_iterations=si_tuple, dtype=dt
                    ),
                    eg.TsNetSolver.from_probabilities(
                        probs, backend=eg.TsNetBackend.Exact, stage_iterations=si_list, dtype=dt
                    ),
                ),
                (
                    eg.TsNetSolver.from_graph_partial_bfs(
                        g,
                        k=8,
                        uniform_perplexity=6.0,
                        backend=eg.TsNetBackend.Exact,
                        stage_iterations=si_tuple,
                        dtype=dt,
                    ),
                    eg.TsNetSolver.from_graph_partial_bfs(
                        g,
                        k=8,
                        uniform_perplexity=6.0,
                        backend=eg.TsNetBackend.Exact,
                        stage_iterations=si_list,
                        dtype=dt,
                    ),
                ),
                (
                    eg.TsNetSolver.from_graph_row_normalized(
                        g, backend=eg.TsNetBackend.Exact, stage_iterations=si_tuple, dtype=dt
                    ),
                    eg.TsNetSolver.from_graph_row_normalized(
                        g, backend=eg.TsNetBackend.Exact, stage_iterations=si_list, dtype=dt
                    ),
                ),
            ]
            for s_si, s_exp in stage_pairs:
                self.assertEqual(s_si.total_iterations, 7)
                l_si = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
                l_exp = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
                s_si.run(l_si)
                s_exp.run(l_exp)
                np.testing.assert_array_equal(l_si.coords(copy=True), l_exp.coords(copy=True))

        for bad_si_val in ((), (2, 2), (1, 2, 3, 4), (0, 2, 2), (-1, 2, 2), np.ones((3, 1), dtype=np.int64)):
            self.assert_no_panic_raises(
                (ValueError,), lambda v=bad_si_val: eg.TsNetSolver(g, stage_iterations=v)  # type: ignore[misc]
            )
        for bad_si_type in ((True, 2, 2), (1.5, 2, 2), "123", {0: 1, 1: 2, 2: 3}, 123):
            self.assert_no_panic_raises(
                (TypeError,), lambda v=bad_si_type: eg.TsNetSolver(g, stage_iterations=v)  # type: ignore[misc]
            )

        # from_knn (per-node & scalar perplexity), from_probabilities, and from_graph_row_normalized
        s_knn_vec = eg.TsNetSolver.from_knn(
            knn, perps, backend=eg.TsNetBackend.FitFft, stage_iterations=(2, 2, 2)
        )
        s_knn_scalar = eg.TsNetSolver.from_knn(
            knn, 8.0, backend=eg.TsNetBackend.BarnesHut, stage_iterations=(2, 2, 2)
        )
        probs = eg.compute_knn_probabilities(knn, perps)
        s_probs = eg.TsNetSolver.from_probabilities(
            probs, backend=eg.TsNetBackend.LinearFft, stage_iterations=(2, 2, 2)
        )

        for solver in (s_knn_vec, s_knn_scalar, s_probs):
            lay = eg.Layout2d.from_coords(init_coords)
            self.assertEqual(solver.run(lay), eg.SolverStatus.Completed)
            self.assertTrue(lay.is_all_finite())

        for dt, np_dtype in ((eg.Dtype.Float64, np.float64), (eg.Dtype.Float32, np.float32)):
            for max_2hop in (None, 4):
                rn_run = eg.TsNetSolver.from_graph_row_normalized(
                    g,
                    w2=0.5,
                    max_2hop_per_node=max_2hop,
                    backend=eg.TsNetBackend.FitFft,
                    stage_iterations=(2, 2, 2),
                    seed=42,
                    dtype=dt,
                )
                rn_step = eg.TsNetSolver.from_graph_row_normalized(
                    g,
                    w2=0.5,
                    max_2hop_per_node=max_2hop,
                    backend=eg.TsNetBackend.FitFft,
                    stage_iterations=(2, 2, 2),
                    seed=42,
                    dtype=dt,
                )
                l_rn_run = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
                l_rn_step = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
                self.assertEqual(rn_run.run(l_rn_run), eg.SolverStatus.Completed)
                while not rn_step.is_finished:
                    rn_step.step(l_rn_step)
                np.testing.assert_array_equal(l_rn_run.coords(copy=True), l_rn_step.coords(copy=True))
                # Stage 3 LR cap <= 2 * N for N=16 (< 100)
                self.assertLessEqual(rn_run.current_stage_lr, 2.0 * g.num_nodes)

        # Validation errors
        self.assert_no_panic_raises(
            (TypeError,),
            lambda: eg.TsNetSolver.pure_2hop(g, backend="bad"),  # type: ignore[arg-type]
        )
        self.assert_no_panic_raises(
            (TypeError,),
            lambda: eg.TsNetSolver.pure_2hop(g, backend=123),  # type: ignore[arg-type]
        )
        self.assert_no_panic_raises(
            (ValueError,),
            lambda: eg.TsNetSolver.pure_2hop(g, interpolation_order=2),
        )
        self.assert_no_panic_raises((TypeError,), lambda: eg.TsNetSolver.pure_2hop(g, learning_rate=True))
        self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetSolver.from_graph_row_normalized(g, w2=-0.1))
        self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetSolver.from_graph_row_normalized(g, degree_beta=-0.1))
        rn_beta = eg.TsNetSolver.from_graph_row_normalized(
            g,
            w2=0.5,
            max_2hop_per_node=4,
            degree_beta=0.35,
            backend=eg.TsNetBackend.FitFft,
            stage_iterations=(2, 2, 2),
            seed=42,
        )
        l_rn_beta = eg.Layout2d.from_coords(init_coords)
        self.assertEqual(rn_beta.run(l_rn_beta), eg.SolverStatus.Completed)
        self.assertTrue(l_rn_beta.is_all_finite())
        self.assert_no_panic_raises((ValueError,), lambda: s_probs.step(eg.Layout2d.zeros(3)))
        self.assert_no_panic_raises(
            (TypeError,),
            lambda: eg.TsNetSolver(g, iterations_stage1=2),  # type: ignore[call-arg]
        )

    def test_tsnet_presets_interpolation_default_and_effective_lr(self) -> None:
        g = _make_grid(4, 4)
        init_coords = _seeded_coords(16, seed=23, scale=1.0)

        # 1. from_graph_row_normalized aligned defaults (w2=0.5, max_2hop_per_node=32, TwoStepRandomWalk)
        rn_params = inspect.signature(eg.TsNetSolver.from_graph_row_normalized).parameters
        self.assertEqual(rn_params["w2"].default, 0.5)
        self.assertEqual(rn_params["max_2hop_per_node"].default, 32)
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
        l_auto_n = eg.Layout2d.from_coords(init_coords)
        l_auto_b = eg.Layout2d.from_coords(init_coords)
        eg.TsNetSolver.pure_2hop(
            g, backend=eg.TsNetBackend.Auto2d, exact_threshold=0, interpolation_order=None, stage_iterations=(2, 2, 2), seed=42
        ).run(l_auto_n)
        eg.TsNetSolver.pure_2hop(
            g, backend=eg.TsNetBackend.Auto2d, exact_threshold=0, interpolation_order=eg.InterpolationOrder.Bilinear, stage_iterations=(2, 2, 2), seed=42
        ).run(l_auto_b)
        np.testing.assert_array_equal(l_auto_n.coords(copy=True), l_auto_b.coords(copy=True))

        # 3. Presets (rn_tsnet, graph_tsne, l_tsnet) preserve preset defaults & current_effective_lr
        s_pure_lr = eg.TsNetSolver.pure_2hop(g, backend=eg.TsNetBackend.Exact, seed=42)
        s_rn_preset = eg.TsNetSolver.rn_tsnet(g, backend=eg.TsNetBackend.Exact, seed=42)
        s_gts_preset = eg.TsNetSolver.graph_tsne(g, backend=eg.TsNetBackend.Exact, seed=42)
        s_l_preset = eg.TsNetSolver.l_tsnet(g, backend=eg.TsNetBackend.Exact, seed=42)

        self.assertEqual(s_rn_preset.total_iterations, 1000)
        self.assertEqual(s_gts_preset.total_iterations, 1000)
        self.assertEqual(s_l_preset.total_iterations, 1000)
        self.assertAlmostEqual(s_rn_preset.current_effective_lr, s_pure_lr.current_effective_lr / 25.0, places=12)
        self.assertAlmostEqual(s_gts_preset.current_effective_lr, s_pure_lr.current_effective_lr / 25.0, places=12)
        self.assertGreater(s_l_preset.current_effective_lr, 0.0)

        # Verify graph_tsne matches explicit w2=0.0, max_2hop=0, lr_warmup_steps=25, max_step_norm=2.0
        s_gts_fast = eg.TsNetSolver.graph_tsne(
            g, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42
        )
        s_gts_manual = eg.TsNetSolver.from_graph_row_normalized(
            g,
            w2=0.0,
            max_2hop_per_node=0,
            backend=eg.TsNetBackend.Exact,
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

        # Verify l_tsnet preserves jacobi_precondition=False, learning_rate=200.0, and handles n <= 2
        s_l_def = eg.TsNetSolver.l_tsnet(g, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2), seed=42)
        s_l_jac = eg.TsNetSolver.l_tsnet(
            g, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2), jacobi_precondition=True, seed=42
        )
        l_ld = eg.Layout2d.from_coords(init_coords)
        l_lj = eg.Layout2d.from_coords(init_coords)
        s_l_def.run(l_ld)
        s_l_jac.run(l_lj)
        self.assertFalse(np.allclose(l_ld.coords(copy=True), l_lj.coords(copy=True)))
        self.assertEqual(s_l_def.current_effective_lr, 0.0)

        for n_edge in (0, 1, 2):
            g_edge = eg.Graph.from_edges(n_edge, [(0, 1)] if n_edge == 2 else [], directed=False)
            s_edge = eg.TsNetSolver.l_tsnet(g_edge, stage_iterations=(2, 2), seed=42)
            l_edge = eg.Layout2d.zeros(n_edge)
            s_edge.run(l_edge)
            self.assertTrue(l_edge.is_all_finite())

        # Manifold2d + rn_tsnet with warmup & max_step_norm + validation errors
        s_m2 = eg.TsNetSolver.rn_tsnet(
            g,
            target=eg.TargetKind.Manifold2d,
            backend=eg.TsNetBackend.Exact,
            rn_w2=0.25,
            rn_max_2hop=8,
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

        # Verify rn_tsnet defaults rn_max_2hop=32 while explicit rn_max_2hop=None runs uncapped
        self.assertEqual(inspect.signature(eg.TsNetSolver.rn_tsnet).parameters["rn_max_2hop"].default, 32)
        g_dense2 = eg.Graph.from_edges(
            48,
            [(0, i) for i in range(1, 41)] + [(i, i + 1) for i in range(1, 47)],
            directed=False,
            sanitize=True,
        )
        c_dense2 = _seeded_coords(48, seed=13, scale=1.0)
        s_rn_cap32 = eg.TsNetSolver.rn_tsnet(g_dense2, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42)
        s_rn_uncap = eg.TsNetSolver.rn_tsnet(
            g_dense2, rn_max_2hop=None, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42
        )
        l_cap32 = eg.Layout2d.from_coords(c_dense2)
        l_uncap = eg.Layout2d.from_coords(c_dense2)
        s_rn_cap32.run(l_cap32)
        s_rn_uncap.run(l_uncap)
        self.assertFalse(np.allclose(l_cap32.coords(copy=True), l_uncap.coords(copy=True)))

        self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetSolver.rn_tsnet(g, rn_w2=-0.1))
        self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetSolver.rn_tsnet(g, max_step_norm=0.0))
        self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetSolver.l_tsnet(g, stage_iterations=(2, 2, 2)))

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

    def test_sgd_solver_all_constructors_schedules_and_manifolds(self) -> None:
        g = _make_grid(4, 4)
        n = g.num_nodes
        init_coords = _seeded_coords(n, seed=17, scale=1.5)

        # 1. from_pairs & from_pairs_with_hinges + schedule families + bit-exact f64 & f32
        c4_base = _seeded_coords(4, seed=9, scale=0.5)
        for sched in (
            eg.SgdScheduleKind.Exponential,
            eg.SgdScheduleKind.Linear,
            eg.SgdScheduleKind.Quadratic,
            eg.SgdScheduleKind.Reciprocal,
            eg.SgdScheduleKind.Constant,
        ):
            for dt in (eg.Dtype.Float64, eg.Dtype.Float32):
                s_run = eg.SgdSolver.from_pairs(
                    4, [0, 1, 2], [1, 2, 3], [1.0, 1.0, 1.0], iterations=10, schedule=sched, seed=42, dtype=dt
                )
                s_step = eg.SgdSolver.from_pairs(
                    4, [0, 1, 2], [1, 2, 3], [1.0, 1.0, 1.0], iterations=10, schedule=sched, seed=42, dtype=dt
                )
                c4 = _to_float_array(c4_base, dt)
                l_run = eg.Layout2d.from_coords(c4)
                l_step = eg.Layout2d.from_coords(c4)
                self.assertEqual(s_run.num_springs, 3)
                self.assertEqual(s_run.num_hinges, 0)
                self.assertGreater(s_run.current_eta, 0.0)
                self.assertEqual(s_run.run(l_run), eg.SolverStatus.Completed)
                self.assertEqual(s_run.current_eta, 0.0)
                s_step.run_steps(l_step, 4)
                while not s_step.is_finished:
                    s_step.step(l_step)
                np.testing.assert_array_equal(l_run.coords(copy=True), l_step.coords(copy=True))

        sh = eg.SgdSolver.from_pairs_with_hinges(
            3,
            [0],
            [1],
            [1.0],
            [0],
            [2],
            [2.0],
            iterations=8,
            seed=42,
        )
        self.assertEqual(sh.num_springs, 1)
        self.assertEqual(sh.num_hinges, 1)
        lh = eg.Layout2d.from_coords([[0.0, 0.0], [3.0, 0.0], [0.0, 0.2]])
        self.assertEqual(sh.run(lh), eg.SolverStatus.Completed)
        self.assertTrue(lh.is_all_finite())

        sh_kw = eg.SgdSolver.from_pairs_with_hinges(
            3,
            [0],
            [1],
            [1.0],
            [0],
            [2],
            [2.0],
            spring_dji=[1.0],
            spring_wij=[1.0],
            spring_wji=[1.0],
            hinge_dji=[2.0],
            hinge_wij=[0.25],
            hinge_wji=[0.25],
            iterations=8,
            seed=42,
        )
        self.assertEqual(sh_kw.num_springs, 1)
        self.assertEqual(sh_kw.num_hinges, 1)

        # 2. __new__, full, sparse_barrier_dog, sparse_barrier_from_landmarks, random_pair, omega, streaming_negatives
        lm = eg.compute_regularized_dog_varadhan_landmarks(g, degree=20, num_landmarks=8, seed=42)
        emb = eg.chebyshev_dog_jl_embedding(g, degree=20, jl_dim=8, seed=42)

        for dt, np_dtype in ((eg.Dtype.Float64, np.float64), (eg.Dtype.Float32, np.float32)):
            s_new = eg.SgdSolver(g, dtype=dt)
            s_full_def = eg.SgdSolver.full(g, dtype=dt)
            self.assertEqual(s_new.total_iterations, 60)
            l_new = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
            l_full_def = eg.Layout2d.from_coords(init_coords.astype(np_dtype))
            s_new.run(l_new)
            s_full_def.run(l_full_def)
            np.testing.assert_array_equal(l_new.coords(copy=True), l_full_def.coords(copy=True))

        s_full = eg.SgdSolver.full(g, iterations=15, seed=42)
        s_dog = eg.SgdSolver.sparse_barrier_dog(
            g, degree=20, num_landmarks=8, barrier_sym=eg.BarrierSymmetry.SymMax, iterations=15, seed=42
        )
        s_lm = eg.SgdSolver.sparse_barrier_from_landmarks(
            g, lm, pivots=[0, 5, 10, 15], barrier_sym=eg.BarrierSymmetry.SymAvg, iterations=15, seed=42
        )
        s_rp = eg.SgdSolver.random_pair(g, pairs_per_node=4, iterations=15, seed=42)
        s_om = eg.SgdSolver.omega(g, emb, k=4, min_dist=1e-3, iterations=15, seed=42)
        s_st = eg.SgdSolver.streaming_negatives(g, negatives_per_node=3, iterations=15, seed=42)

        self.assertIsNone(s_full.stats())
        dog_stats = s_dog.stats()
        lm_stats = s_lm.stats()
        assert dog_stats is not None and lm_stats is not None
        self.assertGreater(dog_stats["n_pairs_1hop"], 0)
        self.assertGreater(dog_stats["n_pairs_hinge"], 0)
        self.assertGreater(lm_stats["gamma_eff"], 0.0)
        self.assertIsNotNone(s_dog.dog_stats())

        for solver in (s_full, s_dog, s_lm, s_rp, s_om, s_st):
            lay = eg.Layout2d.from_coords(init_coords)
            self.assertEqual(solver.run(lay), eg.SolverStatus.Completed)
            self.assertTrue(lay.is_all_finite())

        # 3. Non-Euclidean manifold stepping across all 3 manifolds & both dtypes
        for kind in (
            eg.ManifoldKind.HyperbolicPoincare,
            eg.ManifoldKind.Spherical,
            eg.ManifoldKind.Torus2d,
        ):
            for dt, np_dtype in ((eg.Dtype.Float64, np.float64), (eg.Dtype.Float32, np.float32)):
                ms_run = eg.SgdSolver.full(g, target=eg.TargetKind.Manifold2d, iterations=10, seed=42, dtype=dt)
                ms_step = eg.SgdSolver.full(g, target=eg.TargetKind.Manifold2d, iterations=10, seed=42, dtype=dt)
                ml_run = eg.ManifoldLayout2d.from_coords(kind, (init_coords * 0.25).astype(np_dtype))
                ml_step = eg.ManifoldLayout2d.from_coords(kind, (init_coords * 0.25).astype(np_dtype))

                self.assertEqual(ms_run.run(ml_run), eg.SolverStatus.Completed)
                self.assertEqual(ms_step.run_steps(ml_step, 4), eg.SolverStatus.Running)
                while not ms_step.is_finished:
                    ms_step.step(ml_step)
                self.assertEqual(ms_step.status, eg.SolverStatus.Completed)
                np.testing.assert_array_equal(ml_run.coords(), ml_step.coords())

                c_out = ml_run.coords()
                self.assertTrue(np.all(np.isfinite(c_out)))
                if kind == eg.ManifoldKind.HyperbolicPoincare:
                    self.assertTrue(np.all(c_out[:, 0] ** 2 + c_out[:, 1] ** 2 < 1.0))
                elif kind == eg.ManifoldKind.Spherical:
                    self.assertTrue(np.all((c_out[:, 0] >= 0.0) & (c_out[:, 0] < 2.0 * math.pi)))
                    self.assertTrue(np.all((c_out[:, 1] >= 0.0) & (c_out[:, 1] <= math.pi)))
                else:
                    self.assertTrue(np.all((c_out >= 0.0) & (c_out < 1.0)))

        # Validation errors
        self.assert_no_panic_raises(
            (TypeError,),
            lambda: eg.SgdSolver.full(g, schedule="cosine"),  # type: ignore[arg-type]
        )
        self.assert_no_panic_raises(
            (TypeError,),
            lambda: eg.SgdSolver.sparse_barrier_dog(g, barrier_sym="sym_min"),  # type: ignore[arg-type]
        )
        self.assert_no_panic_raises(
            (TypeError,), lambda: eg.SgdSolver.full(g, iterations=True)
        )
        self.assert_no_panic_raises(
            (IndexError,), lambda: eg.SgdSolver.from_pairs(2, [0], [5], [1.0])
        )


if __name__ == "__main__":
    unittest.main()
