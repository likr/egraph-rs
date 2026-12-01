from __future__ import annotations

import math
import unittest

import egraph as eg
from egraph._core_types import IterativeSolver, LayoutGenerator
import numpy as np


def _make_compound_sample() -> tuple[eg.Graph, list[int | None]]:
    # 0, 1 inside compound 4; 2, 3 inside compound 5; compound 4 & 5 inside root.
    # Edges: (0, 1), (2, 3), (1, 2), (4, 5)
    g = eg.Graph.from_edges(6, [(0, 1), (2, 3), (1, 2), (4, 5)], directed=False)
    parents: list[int | None] = [4, 4, 5, 5, None, None]
    return g, parents


class TestCoseAndFcose(unittest.TestCase):
    def test_compound_hierarchy_validation_and_cluster_augmentation(self) -> None:
        g, parents = _make_compound_sample()
        h = eg.CompoundHierarchy(g, parents=parents)
        self.assertEqual(h.num_nodes, 6)
        self.assertEqual(len(h), 6)
        self.assertEqual(h.parents(), parents)
        self.assertFalse(h.is_compound(0))
        self.assertTrue(h.is_compound(4))
        self.assertEqual(h.depth(0), 1)
        self.assertEqual(h.depth(4), 0)
        self.assertEqual(h.children(None), [4, 5])
        self.assertEqual(h.children(4), [0, 1])

        # Empty (childless) compound node via explicit compound_flags
        g_empty = eg.Graph.from_edges(3, [(0, 1), (1, 2)], directed=False)
        h_empty = eg.CompoundHierarchy(
            g_empty, parents=[None, None, None], compound_flags=[False, False, True]
        )
        self.assertTrue(h_empty.is_compound(2))
        self.assertEqual(h_empty.children(2), [])

        # Fail-fast validation checks
        with self.assertRaises(ValueError):
            eg.CompoundHierarchy(g, parents=[0, None, None, None, None, None])  # self-parent
        with self.assertRaises(ValueError):
            eg.CompoundHierarchy(g, parents=[1, 0, None, None, None, None])  # cycle
        with self.assertRaises(ValueError):
            eg.CompoundHierarchy(g, parents=[9, None, None, None, None, None])  # oob
        with self.assertRaises(ValueError):
            eg.CompoundHierarchy(g, parents=[4, 4])  # length mismatch
        g_anc = eg.Graph.from_edges(3, [(0, 2)], directed=False)
        with self.assertRaises(ValueError):
            eg.CompoundHierarchy(g_anc, parents=[2, 2, None])  # ancestor-descendant edge

        # Cluster-parent augmentation
        g_base = eg.Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)], directed=False)
        aug_g, aug_parents = eg.augment_graph_with_cluster_parents(g_base, [10, 10, 20, 20])
        self.assertEqual(aug_g.num_nodes, 6)
        self.assertEqual(aug_parents, [4, 4, 5, 5, None, None])
        h_aug = eg.CompoundHierarchy(aug_g, parents=aug_parents)
        self.assertTrue(h_aug.is_compound(4))
        self.assertTrue(h_aug.is_compound(5))

    def test_cose_solver_protocol_containment_and_backends(self) -> None:
        g, parents = _make_compound_sample()
        h = eg.CompoundHierarchy(g, parents=parents)

        cfg_def = eg.CoseConfig()
        self.assertEqual(cfg_def.seed, 42)
        self.assertEqual(cfg_def.padding, 10.0)
        self.assertEqual(cfg_def.default_node_width, 30.0)
        self.assertEqual(cfg_def.default_node_height, 30.0)

        for dtype in (eg.Dtype.Float64, eg.Dtype.Float32):
            for backend in (eg.CoseRepulsionBackend.Grid, eg.CoseRepulsionBackend.Exact):
                cfg = eg.CoseConfig(
                    seed=7,
                    max_iterations=40,
                    padding=12.0,
                    default_node_width=20.0,
                    default_node_height=16.0,
                    repulsion_backend=backend,
                )
                solver = eg.CoseSolver(g, parents=h, config=cfg, dtype=dtype)
                self.assertIsInstance(solver, IterativeSolver)
                self.assertEqual(solver.num_nodes, 6)
                self.assertEqual(solver.dtype, dtype)
                self.assertEqual(solver.total_iterations, 40)
                self.assertEqual(solver.status, eg.SolverStatus.Initialized)

                layout = eg.Layout2d.zeros(6, dtype=dtype)
                st1 = solver.step(layout)
                self.assertEqual(solver.iteration, 1)
                self.assertIn(st1, (eg.SolverStatus.Running, eg.SolverStatus.Converged))
                st_end = solver.run(layout)
                self.assertTrue(solver.is_finished)
                self.assertIn(st_end, (eg.SolverStatus.Converged, eg.SolverStatus.Completed))
                self.assertTrue(layout.is_all_finite())

                bounds = solver.compound_bounds()
                self.assertEqual(len(bounds), 6)
                tol = 1e-4 if dtype == eg.Dtype.Float32 else 1e-9
                for comp_id in (4, 5):
                    cb = bounds[comp_id]
                    for child_id in h.children(comp_id):
                        ch = bounds[child_id]
                        self.assertLessEqual(cb.min_x, ch.min_x - 12.0 + tol)
                        self.assertGreaterEqual(cb.max_x, ch.max_x + 12.0 - tol)
                        self.assertLessEqual(cb.min_y, ch.min_y - 12.0 + tol)
                        self.assertGreaterEqual(cb.max_y, ch.max_y + 12.0 - tol)

        # Deterministic reproducibility & incremental run_steps(layout, 0) guard
        l_a = eg.Layout2d.zeros(6)
        l_b = eg.Layout2d.zeros(6)
        cfg_det = eg.CoseConfig(seed=123, max_iterations=15)
        eg.CoseSolver(g, parents=parents, config=cfg_det).run(l_a)
        eg.CoseSolver(g, parents=parents, config=cfg_det).run(l_b)
        np.testing.assert_allclose(l_a.coords(copy=True), l_b.coords(copy=True))

        l_inc = eg.Layout2d.from_coords(
            [[0.0, 0.0], [5.0, 0.0], [30.0, 0.0], [35.0, 0.0], [2.5, 0.0], [32.5, 0.0]]
        )
        s_inc = eg.CoseSolver(
            g, parents=parents, config=eg.CoseConfig(max_iterations=10, incremental=True)
        )
        with self.assertRaises(ValueError):
            s_inc.run_steps(eg.Layout2d.zeros(5), 0)
        s_inc.run_steps(l_inc, 0)
        self.assertEqual(s_inc.iteration, 0)

        # N=0 and N=1 boundaries
        g0 = eg.Graph.from_edges(0, [])
        l0 = eg.Layout2d.zeros(0)
        self.assertEqual(eg.CoseSolver(g0).run(l0), eg.SolverStatus.Converged)
        g1 = eg.Graph.from_edges(1, [])
        l1 = eg.Layout2d.zeros(1)
        self.assertEqual(eg.CoseSolver(g1).run(l1), eg.SolverStatus.Converged)

    def test_fcose_draft_and_constrained_solver(self) -> None:
        g, parents = _make_compound_sample()
        h = eg.CompoundHierarchy(g, parents=parents)

        cfg_proof = eg.FcoseConfig(quality=eg.FcoseQuality.Proof)
        self.assertEqual(cfg_proof.seed, 42)
        self.assertEqual(cfg_proof.padding, 10.0)
        self.assertEqual(cfg_proof.default_node_width, 30.0)
        self.assertEqual(cfg_proof.default_node_height, 30.0)
        self.assertEqual(cfg_proof.max_iterations, 4000)
        self.assertEqual(cfg_proof.sampling_size, 100)

        constraints = eg.FcoseConstraints(
            fixed=[(0, -40.0, 10.0)],
            horizontal_alignments=[[0, 1]],
            vertical_alignments=[[2, 3]],
            relative_horizontal=[(1, 2, 25.0)],
            relative_vertical=[(0, 3, 15.0)],
        )
        constraints.validate(h)
        self.assertFalse(constraints.is_empty())

        for dtype in (eg.Dtype.Float64, eg.Dtype.Float32):
            cfg = eg.FcoseConfig(
                quality=eg.FcoseQuality.Default,
                seed=11,
                max_iterations=25,
                padding=8.0,
            )
            gen = eg.FcoseDraftGenerator(
                g, parents=h, constraints=constraints, config=cfg, dtype=dtype
            )
            self.assertIsInstance(gen, LayoutGenerator)
            draft = gen.generate()
            self.assertEqual(draft.dtype, dtype)
            self.assertEqual(len(gen.compound_bounds()), 6)
            self.assertTrue(draft.is_all_finite())

            solver = eg.FcoseSolver(
                g, parents=h, constraints=constraints, config=cfg, dtype=dtype
            )
            self.assertIsInstance(solver, IterativeSolver)
            layout = eg.Layout2d.zeros(6, dtype=dtype)
            tol = 1e-3 if dtype == eg.Dtype.Float32 else 1e-7

            for _ in range(5):
                solver.step(layout)
                xy = layout.coords(copy=True)
                self.assertAlmostEqual(float(xy[0, 0]), -40.0, delta=tol)
                self.assertAlmostEqual(float(xy[0, 1]), 10.0, delta=tol)
                self.assertAlmostEqual(float(xy[0, 1]), float(xy[1, 1]), delta=tol)
                self.assertAlmostEqual(float(xy[2, 0]), float(xy[3, 0]), delta=tol)
                self.assertGreaterEqual(float(xy[2, 0]) - float(xy[1, 0]), 25.0 - tol)
                self.assertGreaterEqual(float(xy[3, 1]) - float(xy[0, 1]), 15.0 - tol)

            solver.run(layout)
            self.assertTrue(solver.is_finished)
            xy = layout.coords(copy=True)
            self.assertAlmostEqual(float(xy[0, 0]), -40.0, delta=tol)
            self.assertAlmostEqual(float(xy[0, 1]), 10.0, delta=tol)
            self.assertTrue(math.isfinite(float(xy[4, 0])))

        # Incremental mode (use_spectral_init=False)
        cfg_inc = eg.FcoseConfig(use_spectral_init=False, max_iterations=10)
        s_inc = eg.FcoseSolver(g, parents=h, constraints=constraints, config=cfg_inc)
        l_inc = eg.Layout2d.from_coords(
            [[0.0, 0.0], [10.0, 2.0], [5.0, 3.0], [6.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
        )
        s_inc.step(l_inc)
        xy_inc = l_inc.coords(copy=True)
        self.assertAlmostEqual(float(xy_inc[0, 0]), -40.0, places=6)
        self.assertAlmostEqual(float(xy_inc[0, 1]), 10.0, places=6)
        self.assertGreaterEqual(float(xy_inc[2, 0]) - float(xy_inc[1, 0]), 25.0 - 1e-6)

        # Invalid constraints fail fast
        bad_compound = eg.FcoseConstraints(fixed=[(4, 0.0, 0.0)])
        with self.assertRaises(ValueError):
            bad_compound.validate(h)
        bad_cycle = eg.FcoseConstraints(
            relative_horizontal=[(0, 1, 10.0), (1, 0, 10.0)]
        )
        with self.assertRaises(ValueError):
            eg.FcoseSolver(g, parents=h, constraints=bad_cycle)


if __name__ == "__main__":
    unittest.main()
