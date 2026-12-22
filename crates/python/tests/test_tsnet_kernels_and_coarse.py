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


def _make_hub_ring(n_ring: int) -> eg.Graph:
    edges = [(0, v) for v in range(1, n_ring + 1)] + [
        (v, (v % n_ring) + 1) for v in range(1, n_ring + 1)
    ]
    return eg.Graph.from_edges(n_ring + 1, edges, directed=False, sanitize=True)


def _seeded_coords(n: int, seed: int = 42, scale: float = 0.5) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    return rng.uniform(-scale, scale, size=(n, 2)).astype(np.float64)


class TestTsNetKernelsAndCoarse(unittest.TestCase):
    def assert_no_panic_raises(
        self,
        expected: tuple[type[BaseException], ...],
        fn: Callable[[], Any],
    ) -> None:
        with self.assertRaises(expected) as ctx:
            fn()
        self.assertNotIn("PanicException", type(ctx.exception).__name__)

    def test_rn_tsnet_fast_and_stage_two_hop_caps(self) -> None:
        g_hub = _make_hub_ring(90)
        coords = _seeded_coords(91, seed=13)

        fast_sig = inspect.signature(eg.TsNetSolver.rn_tsnet_fast).parameters
        self.assertEqual(fast_sig["w2"].default, 0.5)
        self.assertEqual(fast_sig["max_2hop_per_node"].default, 256)
        self.assertEqual(fast_sig["max_step_norm"].default, 2.0)
        self.assertEqual(fast_sig["kernel_cache_tolerance"].default, 0.005)
        self.assertIs(fast_sig["adaptive_gains"].default, False)
        self.assertIsNone(fast_sig["stage_two_hop_caps"].default)

        s_fast_def = eg.TsNetSolver.rn_tsnet_fast(g_hub, backend=eg.TsNetBackend.Exact, seed=42)
        self.assertEqual(s_fast_def.total_iterations, 500)
        self.assertEqual(s_fast_def.coarse_max_2hop_per_node, 64)
        self.assertIsNone(s_fast_def.probabilities_csr())

        s_fast_caps = eg.TsNetSolver.rn_tsnet_fast(
            g_hub,
            backend=eg.TsNetBackend.Exact,
            stage_two_hop_caps=(4, 4, 24),
            stage_iterations=(2, 2, 2),
            seed=42,
        )
        self.assertEqual(s_fast_caps.coarse_max_2hop_per_node, 4)
        self.assertIsNone(s_fast_caps.probabilities_csr())
        p_coarse = s_fast_caps.to_stage_sparse_probabilities(0)
        p_fine = s_fast_caps.to_stage_sparse_probabilities(2)
        p_full = s_fast_caps.to_sparse_probabilities()
        self.assertLess(p_coarse.nnz, p_fine.nnz)
        np.testing.assert_array_equal(p_fine.indptr(), p_full.indptr())
        np.testing.assert_array_equal(p_fine.indices(), p_full.indices())
        np.testing.assert_array_equal(p_fine.values(), p_full.values())
        self.assertEqual(s_fast_caps.num_edges, p_full.nnz)
        self.assertEqual(s_fast_caps.num_undirected_edges, p_full.nnz // 2)

        lay = eg.Layout2d.from_coords(coords)
        self.assertEqual(s_fast_caps.run(lay), eg.SolverStatus.Completed)
        self.assertTrue(lay.is_all_finite())

        # stage_two_hop_caps on rn_tsnet and from_graph_row_normalized with None (uncapped fine)
        s_rn_caps = eg.TsNetSolver.rn_tsnet(
            g_hub,
            backend=eg.TsNetBackend.Exact,
            stage_two_hop_caps=(8, 8, None),
            stage_iterations=(2, 2, 2),
            seed=42,
        )
        self.assertEqual(s_rn_caps.coarse_max_2hop_per_node, 8)
        self.assertLess(
            s_rn_caps.to_stage_sparse_probabilities(0).nnz,
            s_rn_caps.to_stage_sparse_probabilities(2).nnz,
        )

        s_rn_uniform = eg.TsNetSolver.from_graph_row_normalized(
            g_hub,
            backend=eg.TsNetBackend.Exact,
            stage_two_hop_caps=(16, 16, 16),
            stage_iterations=(2, 2, 2),
            seed=42,
        )
        self.assertIsNone(s_rn_uniform.coarse_max_2hop_per_node)
        lay_u = eg.Layout2d.from_coords(coords)
        self.assertEqual(s_rn_uniform.run(lay_u), eg.SolverStatus.Completed)

        # Fail fast on invalid stage_two_hop_caps lengths, ordering, levels, and types
        for bad_caps in ((4, 8), (4, 8, 16, 32)):
            with self.assertRaises((eg.DimensionMismatchError,)) as ctx_dim:
                eg.TsNetSolver.rn_tsnet_fast(g_hub, stage_two_hop_caps=bad_caps)
            self.assertNotIn("PanicException", type(ctx_dim.exception).__name__)
        for bad_order in ((64, 32, 256), (None, 64, 256), (16, 64, 256), (-1, 64, 256)):
            with self.assertRaises((eg.InvalidInputError,)) as ctx_val:
                eg.TsNetSolver.rn_tsnet(g_hub, stage_two_hop_caps=bad_order)
            self.assertNotIn("PanicException", type(ctx_val.exception).__name__)
        bad_types: tuple[Any, ...] = ("bad", {0: 4, 1: 8, 2: 16}, (True, 8, 16))
        for bad_type in bad_types:
            with self.assertRaises((TypeError,)) as ctx_ty:
                eg.TsNetSolver.from_graph_row_normalized(g_hub, stage_two_hop_caps=bad_type)
            self.assertNotIn("PanicException", type(ctx_ty.exception).__name__)
        self.assert_no_panic_raises(
            (IndexError,), lambda: s_fast_caps.to_stage_sparse_probabilities(3)
        )

    def test_entropy_kernel_cache_adaptive_gains_stage_momentum_and_csr_ir(self) -> None:
        g = _make_grid(4, 4)
        coords = _seeded_coords(16, seed=7)

        self.assertIn("EntropyKernel", eg.__all__)
        self.assertIs(eg.EntropyKernel, eg._core.EntropyKernel)

        # CSR-backed solvers expose probabilities_csr() tuple matching to_sparse_probabilities()
        s_pure = eg.TsNetSolver.pure_2hop(
            g, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42
        )
        csr = s_pure.probabilities_csr()
        assert csr is not None
        ip, idx, vals = csr
        sp = s_pure.to_sparse_probabilities()
        np.testing.assert_array_equal(ip, sp.indptr())
        np.testing.assert_array_equal(idx, sp.indices())
        np.testing.assert_array_equal(vals, sp.values())
        self.assertEqual(s_pure.num_edges, len(idx))
        self.assertEqual(s_pure.num_undirected_edges, len(idx) // 2)

        # EntropyKernel across Exact, BarnesHut, FitFft, LinearFft
        for ek in (
            eg.EntropyKernel.InverseDistanceLinear,
            eg.EntropyKernel.InverseSquaredSoftened,
        ):
            for backend in (
                eg.TsNetBackend.Exact,
                eg.TsNetBackend.BarnesHut,
                eg.TsNetBackend.FitFft,
                eg.TsNetBackend.LinearFft,
            ):
                s_ek = eg.TsNetSolver.rn_tsnet(
                    g,
                    backend=backend,
                    entropy_kernel=ek,
                    stage_iterations=(2, 2, 2),
                    lambda_r_stage3=0.6,
                    seed=42,
                )
                self.assertEqual(s_ek.entropy_kernel, ek)
                lay_ek = eg.Layout2d.from_coords(coords)
                self.assertEqual(s_ek.run(lay_ek), eg.SolverStatus.Completed)
                self.assertTrue(lay_ek.is_all_finite())

        # Kernel FFT cache hits when kernel_cache_tolerance > 0 vs disabled when 0.0
        s_cached = eg.TsNetSolver.rn_tsnet(
            g,
            backend=eg.TsNetBackend.FitFft,
            stage_iterations=(3, 3, 3),
            lambda_r_stage3=0.6,
            learning_rate=0.01,
            kernel_cache_tolerance=0.005,
            seed=42,
        )
        s_uncached = eg.TsNetSolver.rn_tsnet(
            g,
            backend=eg.TsNetBackend.FitFft,
            stage_iterations=(3, 3, 3),
            lambda_r_stage3=0.6,
            learning_rate=0.01,
            kernel_cache_tolerance=0.0,
            seed=42,
        )
        assert s_cached.kernel_cache_tolerance is not None
        assert s_uncached.kernel_cache_tolerance is not None
        self.assertAlmostEqual(s_cached.kernel_cache_tolerance, 0.005)
        self.assertAlmostEqual(s_uncached.kernel_cache_tolerance, 0.0)
        lay_c = eg.Layout2d.from_coords(coords)
        lay_u = eg.Layout2d.from_coords(coords)
        s_cached.run(lay_c)
        s_uncached.run(lay_u)
        st_c = s_cached.last_fft_stats()
        st_u = s_uncached.last_fft_stats()
        assert st_c is not None and st_u is not None
        self.assertGreater(st_c.kernel_cache_hits, 0)
        self.assertEqual(st_c["kernel_cache_hits"], st_c.kernel_cache_hits)
        self.assertEqual(st_u.kernel_cache_hits, 0)
        self.assertLess(s_cached.total_fft_2d_calls, s_uncached.total_fft_2d_calls)

        # TsNetStage.momentum + use_coarse_2hop + adaptive_gains
        st0 = eg.TsNetStage(3, exaggeration=4.0, lambda_c=0.1, momentum=0.5, use_coarse_2hop=False)
        st1 = eg.TsNetStage(3, exaggeration=1.0, lambda_r=0.6, momentum=0.8)
        self.assertEqual(st0.momentum, 0.5)
        self.assertFalse(st0.use_coarse_2hop)
        self.assertEqual(st1.momentum, 0.8)
        probs = eg.graph_12hop_row_normalized_probabilities(g, seed=42)
        s_gain = eg.TsNetSolver.from_probabilities_with_stages(
            probs,
            [st0, st1],
            backend=eg.TsNetBackend.FitFft,
            adaptive_gains=True,
            seed=42,
        )
        s_nogain = eg.TsNetSolver.from_probabilities_with_stages(
            probs,
            [st0, st1],
            backend=eg.TsNetBackend.FitFft,
            adaptive_gains=False,
            seed=42,
        )
        self.assertTrue(s_gain.adaptive_gains)
        self.assertFalse(s_nogain.adaptive_gains)
        lay_g = eg.Layout2d.from_coords(coords)
        lay_ng = eg.Layout2d.from_coords(coords)
        s_gain.run(lay_g)
        s_nogain.run(lay_ng)
        self.assertFalse(np.allclose(lay_g.coords(copy=True), lay_ng.coords(copy=True)))

        # Invalid stage momentum, coarse on CSR, negative kernel_cache_tolerance
        self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetStage(4, momentum=1.0))
        self.assert_no_panic_raises((ValueError,), lambda: eg.TsNetStage(4, momentum=-0.1))
        self.assert_no_panic_raises(
            (ValueError,),
            lambda: eg.TsNetSolver.rn_tsnet(g, kernel_cache_tolerance=-0.01),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.TsNetSolver.from_probabilities_with_stages(
                probs, [eg.TsNetStage(4, use_coarse_2hop=True)]
            ),
        )

        # EmpiricalRandomWalk weighting with coarse-to-fine caps matches CSR expansion
        g_hub_emp = _make_hub_ring(90)
        coords_emp = _seeded_coords(91, seed=13)
        s_emp_coarse = eg.TsNetSolver.from_graph_row_normalized(
            g_hub_emp,
            w2=0.5,
            max_2hop_per_node=24,
            stage_two_hop_caps=(4, 4, 24),
            two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
            stage_iterations=(2, 2, 2),
            backend=eg.TsNetBackend.Exact,
            seed=42,
        )
        s_uni_coarse = eg.TsNetSolver.from_graph_row_normalized(
            g_hub_emp,
            w2=0.5,
            max_2hop_per_node=24,
            stage_two_hop_caps=(4, 4, 24),
            two_hop_weighting=eg.TwoHopWeightingMode.Uniform,
            stage_iterations=(2, 2, 2),
            backend=eg.TsNetBackend.Exact,
            seed=42,
        )
        p_emp_c0 = s_emp_coarse.to_stage_sparse_probabilities(0)
        p_uni_c0 = s_uni_coarse.to_stage_sparse_probabilities(0)
        self.assertTrue(
            p_emp_c0.nnz != p_uni_c0.nnz
            or not np.allclose(p_emp_c0.values(), p_uni_c0.values())
        )
        l_emp_c = eg.Layout2d.from_coords(coords_emp)
        self.assertEqual(s_emp_coarse.run(l_emp_c), eg.SolverStatus.Completed)
        self.assertTrue(l_emp_c.is_all_finite())

        s_emp_full = eg.TsNetSolver.from_graph_row_normalized(
            g_hub_emp,
            w2=0.5,
            max_2hop_per_node=24,
            two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
            stage_iterations=(2, 2, 2),
            backend=eg.TsNetBackend.Exact,
            seed=42,
        )
        p_emp_full = s_emp_full.to_sparse_probabilities()
        s_emp_csr = eg.TsNetSolver.from_probabilities_with_stages(
            p_emp_full,
            [
                eg.TsNetStage(2, exaggeration=4.0, lambda_c=0.1),
                eg.TsNetStage(2, exaggeration=1.0, lambda_c=0.01),
                eg.TsNetStage(2, exaggeration=1.0, lambda_c=0.0),
            ],
            backend=eg.TsNetBackend.Exact,
            seed=42,
        )
        l_emp_fac = eg.Layout2d.from_coords(coords_emp)
        l_emp_csr = eg.Layout2d.from_coords(coords_emp)
        self.assertEqual(s_emp_full.run(l_emp_fac), eg.SolverStatus.Completed)
        self.assertEqual(s_emp_csr.run(l_emp_csr), eg.SolverStatus.Completed)
        np.testing.assert_allclose(l_emp_fac.coords(copy=True), l_emp_csr.coords(copy=True), atol=1e-12)

    def test_kernel_compensation_policy_and_optimal_nonneg(self) -> None:
        p_none = eg.KernelCompensationPolicy.none()
        p_curv = eg.KernelCompensationPolicy.curvature_compensated(0.5)
        p_sep = eg.KernelCompensationPolicy.hockney_eastwood_separable(0.75)
        p_opt = eg.KernelCompensationPolicy.hockney_eastwood_optimal_nonneg(0.75)

        self.assertEqual(p_none.kind, "none")
        self.assertIsNone(p_none.scale)
        self.assertIsNone(p_none.blend)
        self.assertEqual(p_curv.kind, "curvature_compensated")
        self.assertAlmostEqual(p_curv.scale or 0.0, 0.5)
        self.assertIsNone(p_curv.blend)
        self.assertEqual(p_sep.kind, "hockney_eastwood_separable")
        self.assertAlmostEqual(p_sep.blend or 0.0, 0.75)
        self.assertEqual(p_opt.kind, "hockney_eastwood_optimal_nonneg")
        self.assertAlmostEqual(p_opt.blend or 0.0, 0.75)
        self.assertEqual(p_opt, eg.KernelCompensationPolicy.hockney_eastwood_optimal_nonneg(0.75))
        self.assertNotEqual(p_sep, p_opt)
        self.assertIn("hockney_eastwood_optimal_nonneg", repr(p_opt))

        with self.assertRaises(ValueError):
            eg.KernelCompensationPolicy.curvature_compensated(0.0)
        with self.assertRaises(ValueError):
            eg.KernelCompensationPolicy.hockney_eastwood_separable(1.2)
        with self.assertRaises(ValueError):
            eg.KernelCompensationPolicy.hockney_eastwood_optimal_nonneg(-0.1)

        g = _make_grid(4, 4)
        coords = _seeded_coords(g.num_nodes, seed=19)
        with self.assertRaises(ValueError):
            eg.TsNetSolver(
                g,
                backend=eg.TsNetBackend.FitFft,
                interpolation_order=eg.InterpolationOrder.Cubic,
                kernel_compensation=p_opt,
            )

        s_opt = eg.TsNetSolver.rn_tsnet(
            g,
            backend=eg.TsNetBackend.LinearFft,
            stage_iterations=(2, 2, 2),
            grid_policy=eg.IbFftGridPolicy.fixed(64, 64),
            kernel_compensation=p_opt,
            seed=42,
        )
        self.assertEqual(s_opt.kernel_compensation, p_opt)
        lay_opt = eg.Layout2d.from_coords(coords)
        self.assertEqual(s_opt.run(lay_opt), eg.SolverStatus.Completed)
        self.assertTrue(lay_opt.is_all_finite())


if __name__ == "__main__":
    unittest.main()
