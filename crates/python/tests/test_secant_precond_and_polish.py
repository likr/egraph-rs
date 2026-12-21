from __future__ import annotations

import unittest

import numpy as np

import egraph as eg


def _barbell_graph(c1: int, c2: int) -> eg.Graph:
    edges: list[tuple[int, int]] = []
    for i in range(c1):
        for j in range(i + 1, c1):
            edges.append((i, j))
    for i in range(c1, c1 + c2):
        for j in range(i + 1, c1 + c2):
            edges.append((i, j))
    edges.append((c1 - 1, c1))
    return eg.Graph.from_edge_list(c1 + c2, edges)


def _grid_graph(rows: int, cols: int) -> eg.Graph:
    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if r + 1 < rows:
                edges.append((u, u + cols))
            if c + 1 < cols:
                edges.append((u, u + 1))
    return eg.Graph.from_edge_list(rows * cols, edges)


class TestSecantPrecondAndPolish(unittest.TestCase):
    def test_bridge_compensation_and_tether_weights(self) -> None:
        mesh = _grid_graph(6, 6)
        self.assertEqual(eg.find_tarjan_bridges(mesh), [])
        p_mesh = eg.graph_12hop_row_normalized_probabilities(mesh, seed=42)
        orig_vals = p_mesh.values().copy()
        rep_mesh = eg.apply_escape_gated_bridge_compensation(
            p_mesh, mesh, b_target=0.5, max_mult=12.0
        )
        self.assertEqual(rep_mesh.total_bridges, 0)
        self.assertEqual(rep_mesh.boosted_bridges, 0)
        self.assertEqual(rep_mesh.max_applied_mult, 1.0)
        np.testing.assert_array_equal(p_mesh.values(), orig_vals)

        barbell = _barbell_graph(12, 12)
        bridges = eg.find_tarjan_bridges(barbell)
        self.assertEqual(len(bridges), 1)
        self.assertEqual((bridges[0].u, bridges[0].v, bridges[0].small_side), (11, 12, 12))

        p_barb = eg.graph_12hop_row_normalized_probabilities(barbell, seed=42)
        rep_barb = eg.apply_escape_gated_bridge_compensation(
            p_barb, barbell, b_target=0.2, max_mult=12.0
        )
        self.assertEqual(rep_barb.total_bridges, 1)
        self.assertEqual(rep_barb.boosted_bridges, 1)
        self.assertGreater(rep_barb.max_applied_mult, 1.0)

        tether = eg.build_escape_tether_weights(p_barb, barbell, b_thresh=0.1, max_w=0.4)
        self.assertEqual(tether.dtype, np.float32)
        self.assertEqual(tether.shape, (p_barb.nnz,))
        self.assertGreater(float(tether.max()), 0.0)

    def test_policy_types_and_evr2_helpers(self) -> None:
        legacy = eg.FieldAccelPolicy.legacy_jacobs()
        bcheb = eg.FieldAccelPolicy.csafe_bcheb5_arn()
        pcg = eg.FieldAccelPolicy.csafe_pcg_arn(k_cg=4, virial_init=False)
        self.assertEqual(legacy.kind, "legacy_jacobs")
        self.assertFalse(legacy.virial_init)
        self.assertEqual(bcheb.kind, "csafe_bcheb_arn")
        self.assertEqual(bcheb.k_cheb, 5)
        self.assertIsNotNone(bcheb.lambda0)
        assert bcheb.lambda0 is not None
        self.assertAlmostEqual(bcheb.lambda0, 0.04)
        self.assertTrue(bcheb.virial_init)
        self.assertEqual(pcg.kind, "csafe_pcg_arn")
        self.assertEqual(pcg.k_cg, 4)
        self.assertFalse(pcg.virial_init)

        polish = eg.ScaleNormalizedPolishConfig(
            attr_b=2.0, gamma_end=1.4, polish_frac=0.25
        )
        self.assertAlmostEqual(polish.attr_b, 2.0)
        self.assertAlmostEqual(polish.gamma_end, 1.4)
        self.assertAlmostEqual(polish.polish_frac, 0.25)

        sched = eg.evr2_gated_bsm_schedule(0.75)
        self.assertAlmostEqual(sched.gate, 1.0)
        self.assertAlmostEqual(sched.lambda_s1, 0.25)
        self.assertAlmostEqual(sched.lambda_s2, 0.12)
        self.assertAlmostEqual(sched.lambda_s3, 0.06)
        self.assertEqual(sched.weighting.kind, "relative_long_range_gated")
        self.assertAlmostEqual(eg.evr2_gamma_target(0.35), 1.0)
        self.assertAlmostEqual(eg.evr2_gamma_target(0.70), 1.6)

        with self.assertRaises(eg.InvalidInputError):
            eg.FieldAccelPolicy.csafe_bcheb5_arn(k_cheb=0)
        with self.assertRaises(eg.InvalidInputError):
            eg.FieldAccelPolicy.csafe_bcheb5_arn(lambda0=1.2)
        with self.assertRaises(eg.InvalidInputError):
            eg.ScaleNormalizedPolishConfig(attr_b=0.5)
        with self.assertRaises(eg.InvalidInputError):
            eg.evr2_gated_bsm_schedule(1.1)
        with self.assertRaises(eg.InvalidInputError):
            eg.evr2_gamma_target(-0.1)

    def test_tsnet_secant_arn_and_polish_across_backends(self) -> None:
        graph = _barbell_graph(10, 10)
        n = graph.num_nodes
        backends = [
            eg.TsNetBackend.Exact,
            eg.TsNetBackend.BarnesHut,
            eg.TsNetBackend.FitFft,
            eg.TsNetBackend.LinearFft,
        ]
        polish = eg.ScaleNormalizedPolishConfig(
            attr_b=1.5, gamma_end=1.4, polish_frac=0.2
        )
        bcheb = eg.FieldAccelPolicy.csafe_bcheb5_arn()
        for backend in backends:
            l_default = eg.Layout2d.init(n, seed=7)
            s_default = eg.TsNetSolver.rn_tsnet_fast(
                graph, backend=backend, stage_iterations=(8, 8, 8), seed=7
            )
            self.assertEqual(s_default.run(l_default), eg.SolverStatus.Completed)
            self.assertEqual(s_default.last_virial_scale, 1.0)
            self.assertEqual(s_default.arn_restarts, 0)

            l_explicit_legacy = eg.Layout2d.init(n, seed=7)
            s_explicit_legacy = eg.TsNetSolver.rn_tsnet_fast(
                graph,
                backend=backend,
                stage_iterations=(8, 8, 8),
                accel_policy=eg.FieldAccelPolicy.legacy_jacobs(),
                seed=7,
            )
            self.assertEqual(
                s_explicit_legacy.run(l_explicit_legacy), eg.SolverStatus.Completed
            )
            np.testing.assert_allclose(
                l_default.copy_coords(), l_explicit_legacy.copy_coords()
            )

            l_arn_1 = eg.Layout2d.init(n, seed=7)
            l_arn_2 = eg.Layout2d.init(n, seed=7)
            polish_for_backend = (
                eg.ScaleNormalizedPolishConfig(
                    attr_b=1.5, gamma_end=1.0, polish_frac=0.2
                )
                if backend == eg.TsNetBackend.BarnesHut
                else polish
            )
            s_arn_1 = eg.TsNetSolver.rn_tsnet_fast(
                graph,
                backend=backend,
                stage_iterations=(10, 10, 10),
                accel_policy=bcheb,
                scale_normalized_polish=polish_for_backend,
                seed=7,
            )
            s_arn_2 = eg.TsNetSolver.rn_tsnet_fast(
                graph,
                backend=backend,
                stage_iterations=(10, 10, 10),
                accel_policy=bcheb,
                scale_normalized_polish=polish_for_backend,
                seed=7,
            )
            self.assertEqual(s_arn_1.run(l_arn_1), eg.SolverStatus.Completed)
            self.assertEqual(s_arn_2.run(l_arn_2), eg.SolverStatus.Completed)
            coords_1 = l_arn_1.copy_coords()
            coords_2 = l_arn_2.copy_coords()
            self.assertTrue(bool(np.all(np.isfinite(coords_1))))
            np.testing.assert_array_equal(coords_1, coords_2)
            self.assertGreater(s_arn_1.last_virial_scale, 0.0)
            self.assertIsInstance(s_arn_1.arn_restarts, int)

        with self.assertRaises(eg.UnsupportedOperationError):
            eg.TsNetSolver.rn_tsnet_fast(
                graph,
                backend=eg.TsNetBackend.BarnesHut,
                stage_iterations=(10, 10, 10),
                accel_policy=bcheb,
                scale_normalized_polish=polish,
                seed=7,
            )

    def test_secant_arn_rejects_non_2d_target(self) -> None:
        graph = _grid_graph(3, 3)
        with self.assertRaises((eg.InvalidInputError, eg.UnsupportedOperationError)):
            eg.TsNetSolver.pure_2hop(
                graph,
                target=eg.TargetKind.Layout3d,
                backend=eg.TsNetBackend.Exact,
                accel_policy=eg.FieldAccelPolicy.csafe_bcheb5_arn(),
            )

    def test_factorized_bridge_comp_config_and_tsnet_integration(self) -> None:
        bc_default = eg.BridgeCompConfig()
        self.assertAlmostEqual(bc_default.b_target, 0.5)
        self.assertAlmostEqual(bc_default.max_mult, 12.0)
        bc_custom = eg.BridgeCompConfig(b_target=0.3, max_mult=8.0)
        self.assertAlmostEqual(bc_custom.b_target, 0.3)
        self.assertAlmostEqual(bc_custom.max_mult, 8.0)
        with self.assertRaises(eg.InvalidInputError):
            eg.BridgeCompConfig(b_target=0.0)
        with self.assertRaises(eg.InvalidInputError):
            eg.BridgeCompConfig(max_mult=0.5)

        mesh = _grid_graph(6, 6)
        l_none = eg.Layout2d.init(mesh.num_nodes, seed=11)
        l_bc = eg.Layout2d.init(mesh.num_nodes, seed=11)
        s_none = eg.TsNetSolver.rn_tsnet(
            mesh, backend=eg.TsNetBackend.LinearFft, stage_iterations=(6, 6, 6), seed=11
        )
        s_bc = eg.TsNetSolver.rn_tsnet(
            mesh,
            backend=eg.TsNetBackend.LinearFft,
            stage_iterations=(6, 6, 6),
            bridge_comp=bc_default,
            seed=11,
        )
        self.assertEqual(s_none.run(l_none), eg.SolverStatus.Completed)
        self.assertEqual(s_bc.run(l_bc), eg.SolverStatus.Completed)
        np.testing.assert_array_equal(l_none.copy_coords(), l_bc.copy_coords())

        barb = _barbell_graph(10, 10)
        l_barb = eg.Layout2d.init(barb.num_nodes, seed=11)
        s_barb = eg.TsNetSolver.rn_tsnet_fast(
            barb,
            backend=eg.TsNetBackend.FitFft,
            stage_iterations=(6, 6, 6),
            accel_policy=eg.FieldAccelPolicy.csafe_bcheb5_arn(),
            bridge_comp=bc_default,
            seed=11,
        )
        self.assertEqual(s_barb.run(l_barb), eg.SolverStatus.Completed)
        self.assertTrue(bool(np.all(np.isfinite(l_barb.copy_coords()))))


if __name__ == "__main__":
    unittest.main()
