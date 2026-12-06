from __future__ import annotations

import math
from typing import Any
import unittest

import egraph as eg
from egraph._core_types import (
    IterativeSolver,
    LayoutGenerator,
    LayoutStorage,
    LayoutTransform,
)
import numpy as np
import numpy.typing as npt


def _to_float_array(
    arr: npt.NDArray[np.float64], dtype_str: str
) -> npt.NDArray[np.float64] | npt.NDArray[np.float32]:
    return arr.astype(np.float32) if dtype_str == "float32" else arr.astype(np.float64)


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


class TestLayout3dPolylinesAndErrors(unittest.TestCase):
    def test_exception_hierarchy_and_typed_errors(self) -> None:
        self.assertTrue(issubclass(eg.EgraphError, ValueError))
        for exc_cls in (
            eg.InvalidInputError,
            eg.DimensionMismatchError,
            eg.IndexOutOfBoundsError,
            eg.InvalidCsrError,
            eg.NonFiniteValueError,
            eg.UnsupportedOperationError,
            eg.NumericalBreakdownError,
            eg.BackendUnavailableError,
            eg.DeviceLimitExceededError,
        ):
            self.assertTrue(issubclass(exc_cls, eg.EgraphError))
            self.assertTrue(issubclass(exc_cls, ValueError))
        self.assertTrue(issubclass(eg.IndexOutOfBoundsError, IndexError))

        for new_exc_cls, msg in (
            (eg.BackendUnavailableError, "no adapter"),
            (eg.DeviceLimitExceededError, "buffer exceeds limit"),
        ):
            with self.assertRaises(eg.EgraphError) as ctx_new:
                raise new_exc_cls(msg)
            self.assertIsInstance(ctx_new.exception, new_exc_cls)
            self.assertIsInstance(ctx_new.exception, ValueError)
            self.assertEqual(str(ctx_new.exception), msg)

        g = _make_grid(3, 3)

        with self.assertRaises(eg.InvalidInputError) as ctx_inp:
            eg.SgdSolver.full(g, eps=0.0)
        self.assertIsInstance(ctx_inp.exception, ValueError)

        with self.assertRaises(eg.DimensionMismatchError):
            eg.SgdSolver.full(g, target=eg.TargetKind.Layout2d).step(eg.Layout2d.zeros(4))

        lay2 = eg.Layout2d.zeros(4)
        lay3 = eg.Layout3d.zeros(4)
        laynd = eg.LayoutNd.zeros(4, 3)
        with self.assertRaises(eg.IndexOutOfBoundsError) as ctx_idx:
            lay2.x(99)
        self.assertIsInstance(ctx_idx.exception, IndexError)
        self.assertIsInstance(ctx_idx.exception, ValueError)
        with self.assertRaises(eg.IndexOutOfBoundsError):
            lay3.z(99)
        with self.assertRaises(eg.IndexOutOfBoundsError):
            laynd.get(99, 0)

        with self.assertRaises(eg.InvalidCsrError):
            eg.Graph.from_csr([0, 2, 1], [0, 1])

        with self.assertRaises(eg.NonFiniteValueError):
            eg.Layout3d.from_coords([[0.0, math.nan, 0.0], [1.0, 1.0, 1.0]])

        with self.assertRaises(TypeError):
            eg.SgdSolver.full(g, target="unknown_target")  # type: ignore[arg-type]
        with self.assertRaises(eg.UnsupportedOperationError):
            eg.StressMajorizationSolver(
                g,
                target=eg.TargetKind.Manifold2d,
                backend=eg.StressMajorizationBackend.EuclideanPcg,
            )

    def test_layout3d_lifecycle_solvers_generators_and_metrics(self) -> None:
        g = _make_grid(3, 3)
        n = g.num_nodes
        self.assertEqual(len(eg.Layout3d.zeros(n)), n)
        self.assertTrue(eg.Layout3d.zeros(0).is_empty())

        for dt, np_dtype in ((eg.Dtype.Float64, np.float64), (eg.Dtype.Float32, np.float32)):
            lay = eg.Layout3d.init(n, seed=42, scale=2.0, dtype=dt)
            self.assertEqual(lay.dtype, dt)
            self.assertEqual(lay.num_nodes, n)
            self.assertTrue(lay.is_all_finite())
            self.assertIsInstance(lay, LayoutStorage)

            view = lay.coords(copy=False)
            self.assertEqual(view.shape, (n, 3))
            self.assertEqual(view.dtype, np_dtype)
            orig_x0 = lay.x(0)
            view[0, 2] = 7.5
            self.assertAlmostEqual(lay.z(0), 7.5, places=5)
            lay.set_x(0, 3.25)
            lay.set_y(0, -1.5)
            lay.set_z(0, 2.5)
            self.assertAlmostEqual(lay.x(0), 3.25, places=5)
            self.assertAlmostEqual(lay.y(0), -1.5, places=5)
            self.assertAlmostEqual(lay.z(0), 2.5, places=5)
            self.assertNotAlmostEqual(orig_x0, 999.0)

            copied = lay.copy()
            copied.set_z(1, 42.0)
            self.assertNotAlmostEqual(lay.z(1), 42.0)
            copied.normalize_std(1.5)
            self.assertTrue(copied.is_all_finite())

            base_seq = np.arange(n, dtype=np.float64)
            xs: npt.NDArray[np.floating[Any]] = (
                base_seq.astype(np.float32) if dt == eg.Dtype.Float32 else base_seq.astype(np.float64)
            )
            ys: npt.NDArray[np.floating[Any]] = (
                (base_seq * 0.5).astype(np.float32)
                if dt == eg.Dtype.Float32
                else (base_seq * 0.5).astype(np.float64)
            )
            zs: npt.NDArray[np.floating[Any]] = (
                (-base_seq * 0.25).astype(np.float32)
                if dt == eg.Dtype.Float32
                else (-base_seq * 0.25).astype(np.float64)
            )
            from_xyz = eg.Layout3d.from_xyz(xs, ys, zs, dtype=dt)
            self.assertEqual(from_xyz.dtype, dt)
            np.testing.assert_allclose(from_xyz.coords(copy=True)[:, 2], zs, atol=1e-5)

            for gen in (
                eg.ClassicalMds(g, target=eg.TargetKind.Layout3d, dtype=dt),
                eg.PivotMds(g, target=eg.TargetKind.Layout3d, num_pivots=4, min_degree=1, dtype=dt),
                eg.Hde(g, target=eg.TargetKind.Layout3d, dimensions=6, dtype=dt),
                eg.RdMds(g, target=eg.TargetKind.Layout3d, dtype=dt),
                eg.KorenSpectral(g, target=eg.TargetKind.Layout3d, dtype=dt),
            ):
                self.assertIsInstance(gen, LayoutGenerator)
                out_l3 = gen.generate()
                self.assertIsInstance(out_l3, eg.Layout3d)
                self.assertEqual(out_l3.dtype, dt)
                self.assertTrue(out_l3.is_all_finite())

            for solver in (
                eg.SgdSolver.full(g, target=eg.TargetKind.Layout3d, iterations=5, seed=7, dtype=dt),
                eg.StressMajorizationSolver(
                    g, target=eg.TargetKind.Layout3d, max_iterations=5, dtype=dt
                ),
                eg.KamadaKawaiSolver(g, target=eg.TargetKind.Layout3d, max_iterations=5, dtype=dt),
                eg.MaxentStressSolver(
                    g,
                    target=eg.TargetKind.Layout3d,
                    backend=eg.ForceBackend.BarnesHut,
                    stages=2,
                    steps_per_stage=2,
                    dtype=dt,
                ),
                eg.FruchtermanReingoldSolver(
                    g, target=eg.TargetKind.Layout3d, backend=eg.FrBackend.BarnesHut, iterations=5, dtype=dt
                ),
                eg.LinLogSolver(
                    g, target=eg.TargetKind.Layout3d, backend=eg.ForceBackend.BarnesHut, iterations=5, dtype=dt
                ),
                eg.ForceAtlas2Solver(
                    g, target=eg.TargetKind.Layout3d, backend=eg.ForceBackend.BarnesHut, iterations=5, dtype=dt
                ),
                eg.YifanHuSolver(
                    g, target=eg.TargetKind.Layout3d, max_iterations_per_level=4, dtype=dt
                ),
                eg.TsNetSolver.pure_2hop(
                    g,
                    target=eg.TargetKind.Layout3d,
                    backend=eg.TsNetBackend.BarnesHut,
                    stage_iterations=(2, 2, 2),
                    dtype=dt,
                ),
                eg.GuMapSolver.from_graph_dog(
                    g, max_2hop_per_node=16, target=eg.TargetKind.Layout3d, num_landmarks=4, iterations=5, dtype=dt
                ),
                eg.TFdpSolver(
                    g,
                    target=eg.TargetKind.Layout3d,
                    backend=eg.FieldRepulsionBackend.BarnesHut,
                    iterations=5,
                    dtype=dt,
                ),
            ):
                self.assertIsInstance(solver, IterativeSolver)
                l3_run = eg.Layout3d.init(n, seed=17, dtype=dt)
                l3_step = l3_run.copy()
                self.assertEqual(solver.run(l3_run), eg.SolverStatus.Completed)
                self.assertTrue(l3_run.is_all_finite())
                self.assertGreater(eg.neighborhood_preservation_2hop(g, l3_run), 0.0)
                self.assertTrue(math.isfinite(eg.scale_normalized_stress(g, l3_run)))
                rep = eg.evaluate_metrics(
                    g,
                    l3_run,
                    [
                        eg.MetricTarget.NeighborhoodPreservation1Hop,
                        eg.MetricTarget.NeighborhoodPreservation2Hop,
                    ],
                )
                self.assertIsNotNone(rep.neighborhood_preservation_2hop)
                self.assertTrue(l3_step.is_all_finite())

    def test_uaf_safe_edge_polylines_and_fdeb_targets(self) -> None:
        g = _make_grid(3, 3)
        n = g.num_nodes
        for dt, np_dtype in ((eg.Dtype.Float64, np.float64), (eg.Dtype.Float32, np.float32)):
            for target_lay in (
                eg.Layout2d.init(n, seed=9, scale=3.0, dtype=dt),
                eg.Layout3d.init(n, seed=9, scale=3.0, dtype=dt),
                eg.LayoutNd.init(n, 4, seed=9, scale=3.0, dtype=dt),
            ):
                poly_run = eg.EdgePolylines.straight_line(g, target_lay)
                poly_from_graph = eg.EdgePolylines.straight_line_from_graph(g, target_lay)
                np.testing.assert_array_equal(
                    poly_run.edge_offsets(copy=True), poly_from_graph.edge_offsets(copy=True)
                )
                np.testing.assert_array_equal(
                    poly_run.points(copy=True), poly_from_graph.points(copy=True)
                )
                poly_step = poly_run.copy()
                offs_before = poly_run.edge_offsets(copy=False)
                pts_before = poly_run.points(copy=False)
                offs_snapshot = offs_before.copy()
                old_snapshot = pts_before.copy()
                self.assertEqual(int(offs_snapshot[-1]), 2 * g.num_edges)
                self.assertEqual(poly_run.num_edges, g.num_edges)
                self.assertEqual(poly_run.dtype, dt)

                f_run = eg.FdebSolver(poly_run, cycles=3, steps_per_cycle=4)
                f_step = eg.FdebSolver(poly_step, cycles=3, steps_per_cycle=4)
                self.assertEqual(f_run.run(poly_run), eg.SolverStatus.Completed)
                while not f_step.is_finished:
                    f_step.step(poly_step)

                # Retained (edge_offsets, points) snapshot pair must remain intact and synchronized.
                np.testing.assert_array_equal(offs_before, offs_snapshot)
                np.testing.assert_array_equal(pts_before, old_snapshot)
                self.assertEqual(int(offs_before[-1]), pts_before.shape[0])

                pts_after = poly_run.points(copy=False)
                offs_after = poly_run.edge_offsets(copy=False)
                self.assertEqual(pts_after.dtype, np_dtype)
                self.assertGreater(poly_run.total_points, 2 * g.num_edges)
                self.assertEqual(int(offs_after[-1]), pts_after.shape[0])
                self.assertTrue(poly_run.is_all_finite())
                np.testing.assert_array_equal(pts_after, poly_step.points(copy=True))

    def test_option1_backend_matrix_and_manifold_kind_lock(self) -> None:
        g = _make_grid(3, 3)
        illegal_pairs: list[tuple[str, object]] = [
            (
                "TsNet layout_nd + fit_fft",
                lambda: eg.TsNetSolver.pure_2hop(
                    g, target=eg.TargetKind.LayoutNd, backend=eg.TsNetBackend.FitFft
                ),
            ),
            (
                "TsNet layout3d + fit_fft",
                lambda: eg.TsNetSolver.pure_2hop(
                    g, target=eg.TargetKind.Layout3d, backend=eg.TsNetBackend.FitFft
                ),
            ),
            (
                "TFdp layout_nd + ib_fft",
                lambda: eg.TFdpSolver(
                    g, target=eg.TargetKind.LayoutNd, backend=eg.FieldRepulsionBackend.IbFft
                ),
            ),
            (
                "IbUmap layout3d + ib_fft",
                lambda: eg.IbUmapSolver(
                    g, target=eg.TargetKind.Layout3d, backend=eg.FieldRepulsionBackend.IbFft
                ),
            ),
            (
                "IbUmap layout3d + barnes_hut",
                lambda: eg.IbUmapSolver(
                    g, target=eg.TargetKind.Layout3d, backend=eg.FieldRepulsionBackend.BarnesHut
                ),
            ),
            (
                "Maxent layout_nd + barnes_hut",
                lambda: eg.MaxentStressSolver(
                    g, target=eg.TargetKind.LayoutNd, backend=eg.ForceBackend.BarnesHut
                ),
            ),
            (
                "FR manifold2d + barnes_hut",
                lambda: eg.FruchtermanReingoldSolver(
                    g, target=eg.TargetKind.Manifold2d, backend=eg.FrBackend.BarnesHut
                ),
            ),
            (
                "LinLog layout_nd + barnes_hut",
                lambda: eg.LinLogSolver(
                    g, target=eg.TargetKind.LayoutNd, backend=eg.ForceBackend.BarnesHut
                ),
            ),
            (
                "FA2 layout_nd + barnes_hut",
                lambda: eg.ForceAtlas2Solver(
                    g, target=eg.TargetKind.LayoutNd, backend=eg.ForceBackend.BarnesHut
                ),
            ),
        ]
        for label, fn in illegal_pairs:
            with self.assertRaises(eg.UnsupportedOperationError, msg=label):
                fn()  # type: ignore[operator]

        # ManifoldKind locking: first layout locks the manifold kind; mixed manifold raises.
        m_hyp = eg.ManifoldLayout2d.init(eg.ManifoldKind.HyperbolicPoincare, 9, scale=0.2, seed=1)
        m_sph = eg.ManifoldLayout2d.init(eg.ManifoldKind.Spherical, 9, scale=0.2, seed=2)
        for make_m in (
            lambda: eg.SgdSolver.full(g, target=eg.TargetKind.Manifold2d, iterations=4),
            lambda: eg.TsNetSolver.pure_2hop(
                g,
                target=eg.TargetKind.Manifold2d,
                backend=eg.TsNetBackend.Exact,
                stage_iterations=(1, 1, 1),
            ),
            lambda: eg.GuMapSolver.from_graph_dog(
                g, target=eg.TargetKind.Manifold2d, num_landmarks=4, iterations=4
            ),
        ):
            s = make_m()
            s.step(m_hyp)
            with self.assertRaises((eg.UnsupportedOperationError, eg.DimensionMismatchError)):
                s.step(m_sph)

        # Keyword-only '*' guards & Runtime Protocols
        with self.assertRaises(TypeError):
            eg.SgdSolver.full(g, eg.TargetKind.Layout2d)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            eg.SpatialIntruderRefiner(g, 4)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            eg.TsNetSolver.from_graph_partial_bfs(g, 8)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            eg.ClassicalMds(g, eg.TargetKind.Layout2d)  # type: ignore[call-arg]

        pfs = eg.PfsPrimeOverlapRemoval.from_radii([0.2] * 9)
        self.assertIsInstance(pfs, LayoutTransform)

    def test_tsnet_explicit_backend_target_guards(self) -> None:
        g = _make_grid(3, 3)
        n = g.num_nodes

        s2 = eg.TsNetSolver.pure_2hop(
            g,
            target=eg.TargetKind.Layout2d,
            backend=eg.TsNetBackend.FitFft,
            stage_iterations=(2, 2, 2),
            seed=42,
        )
        l2 = eg.Layout2d.init(n, seed=7)
        self.assertEqual(s2.run(l2), eg.SolverStatus.Completed)
        self.assertEqual(s2.resolved_backend, eg.TsNetBackend.FitFft)
        self.assertTrue(l2.is_all_finite())

        s3 = eg.TsNetSolver.pure_2hop(
            g,
            target=eg.TargetKind.Layout3d,
            backend=eg.TsNetBackend.BarnesHut,
            stage_iterations=(2, 2, 2),
            seed=42,
        )
        l3 = eg.Layout3d.init(n, seed=7)
        self.assertEqual(s3.run(l3), eg.SolverStatus.Completed)
        self.assertEqual(s3.resolved_backend, eg.TsNetBackend.BarnesHut)
        self.assertTrue(l3.is_all_finite())

        illegal_backend_pairs: list[tuple[str, object]] = [
            (
                "fit_fft on layout3d",
                lambda: eg.TsNetSolver.pure_2hop(
                    g, target=eg.TargetKind.Layout3d, backend=eg.TsNetBackend.FitFft
                ),
            ),
            (
                "linear_fft on layout3d",
                lambda: eg.TsNetSolver.pure_2hop(
                    g, target=eg.TargetKind.Layout3d, backend=eg.TsNetBackend.LinearFft
                ),
            ),
            (
                "fit_fft on layout_nd",
                lambda: eg.TsNetSolver.pure_2hop(
                    g, target=eg.TargetKind.LayoutNd, backend=eg.TsNetBackend.FitFft
                ),
            ),
            (
                "barnes_hut on layout_nd",
                lambda: eg.TsNetSolver.pure_2hop(
                    g, target=eg.TargetKind.LayoutNd, backend=eg.TsNetBackend.BarnesHut
                ),
            ),
            (
                "fit_fft on manifold2d",
                lambda: eg.TsNetSolver.pure_2hop(
                    g, target=eg.TargetKind.Manifold2d, backend=eg.TsNetBackend.FitFft
                ),
            ),
            (
                "barnes_hut on manifold2d",
                lambda: eg.TsNetSolver.pure_2hop(
                    g, target=eg.TargetKind.Manifold2d, backend=eg.TsNetBackend.BarnesHut
                ),
            ),
        ]
        for label, fn in illegal_backend_pairs:
            with self.assertRaises(eg.UnsupportedOperationError, msg=label):
                fn()  # type: ignore[operator]


if __name__ == "__main__":
    unittest.main()
