from __future__ import annotations

import math
import unittest

import egraph as eg
import numpy as np


def _make_double_barbell() -> eg.Graph:
    edges: list[tuple[int, int]] = []
    for base in (0, 4):
        for i in range(4):
            for j in range(i + 1, 4):
                edges.append((base + i, base + j))
    edges.extend([(3, 4), (2, 5)])
    return eg.Graph.from_edges(8, edges, directed=False, sanitize=True)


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


class TestWaveDOptIns(unittest.TestCase):
    def test_bridge_comp_r_eff_min_opt_in(self) -> None:
        g = _make_double_barbell()
        cfg_def = eg.BridgeCompConfig()
        self.assertIsNone(cfg_def.r_eff_min)

        cfg_reff = eg.BridgeCompConfig(b_target=0.5, max_mult=12.0, r_eff_min=0.5)
        self.assertAlmostEqual(cfg_reff.r_eff_min or 0.0, 0.5)
        self.assertIn("r_eff_min=Some(0.5)", repr(cfg_reff))

        with self.assertRaises(ValueError):
            eg.BridgeCompConfig(r_eff_min=0.0)
        with self.assertRaises(ValueError):
            eg.BridgeCompConfig(r_eff_min=float("nan"))

        p_base = eg.graph_row_normalized_probabilities(g)
        p_reff = eg.graph_row_normalized_probabilities(g)
        rep_base = eg.apply_escape_gated_bridge_compensation_with_config(p_base, g, cfg_def)
        rep_reff = eg.apply_escape_gated_bridge_compensation_with_config(p_reff, g, cfg_reff)
        self.assertEqual(rep_base.total_bridges, 0)
        self.assertGreater(rep_reff.boosted_bridges, 0)
        self.assertAlmostEqual(float(np.sum(p_reff.values())), 1.0, places=9)

    def test_tsnet_amari_spectral_exag_and_release_damping(self) -> None:
        g = _make_grid(4, 4)
        coords = np.random.default_rng(42).uniform(-0.5, 0.5, size=(16, 2)).astype(np.float64)

        es_def = eg.ExaggerationSchedulePolicy.fixed_stages()
        es_spec = eg.ExaggerationSchedulePolicy.spectral_below_critical(0.15)
        self.assertEqual(es_def.kind, "fixed_stages")
        self.assertIsNone(es_def.margin)
        self.assertEqual(es_spec.kind, "spectral_below_critical")
        self.assertAlmostEqual(es_spec.margin or 0.0, 0.15)
        self.assertIn("spectral_below_critical", repr(es_spec))
        with self.assertRaises(ValueError):
            eg.ExaggerationSchedulePolicy.spectral_below_critical(0.0)
        with self.assertRaises(ValueError):
            eg.ExaggerationSchedulePolicy.spectral_below_critical(1.0)

        rd_std = eg.ExaggerationReleasePolicy.standard()
        rd_zeta = eg.ExaggerationReleasePolicy.critically_damped_zeta_one()
        self.assertEqual(rd_std.kind, "standard")
        self.assertEqual(rd_zeta.kind, "critically_damped_zeta_one")

        probs = eg.graph_row_normalized_probabilities(g)
        alpha_crit = eg.compute_critical_exaggeration(g, probs)
        self.assertTrue(math.isfinite(alpha_crit) and alpha_crit > 0.0)

        x, v = eg.critically_damped_release_step(4.0, 0.0, 1.0, 0.5, 1.0)
        self.assertGreaterEqual(x, 1.0)
        self.assertLess(x, 4.0)
        self.assertLess(v, 0.0)
        with self.assertRaises(ValueError):
            eg.critically_damped_release_step(4.0, 0.0, 1.0, -0.1, 1.0)

        with self.assertRaises(ValueError):
            eg.TsNetSolver(g, amari_alpha=1.0)

        solver = eg.TsNetSolver.rn_tsnet(
            g,
            backend=eg.TsNetBackend.LinearFft,
            stage_iterations=(2, 2, 2),
            amari_alpha=0.5,
            exaggeration_schedule=es_spec,
            release_damping=rd_zeta,
            seed=42,
        )
        self.assertAlmostEqual(solver.amari_alpha or 0.0, 0.5)
        self.assertEqual(solver.exaggeration_schedule, es_spec)
        self.assertEqual(solver.release_damping, rd_zeta)

        lay = eg.Layout2d.from_coords(coords)
        self.assertEqual(solver.run(lay), eg.SolverStatus.Completed)
        self.assertTrue(lay.is_all_finite())

    def test_stress_majorization_dual_leverage_opt_in(self) -> None:
        g = _make_grid(4, 4)
        coords = np.random.default_rng(7).uniform(-1.0, 1.0, size=(16, 2)).astype(np.float64)

        sp_none = eg.StressSparsificationPolicy.none()
        sp_pure = eg.StressSparsificationPolicy.pure_resistance(0.25, seed=9)
        sp_dual = eg.StressSparsificationPolicy.dual_leverage(0.25, seed=9)
        self.assertEqual(sp_none.kind, "none")
        self.assertIsNone(sp_none.epsilon)
        self.assertEqual(sp_pure.kind, "pure_resistance")
        self.assertEqual(sp_dual.kind, "dual_leverage")
        self.assertAlmostEqual(sp_dual.epsilon or 0.0, 0.25)
        self.assertEqual(sp_dual.seed, 9)
        with self.assertRaises(ValueError):
            eg.StressSparsificationPolicy.dual_leverage(0.0)
        with self.assertRaises(ValueError):
            eg.StressSparsificationPolicy.dual_leverage(1.0)

        solver = eg.StressMajorizationSolver(
            g, max_iterations=10, sparsification=sp_dual
        )
        lay = eg.Layout2d.from_coords(coords)
        self.assertEqual(solver.run(lay), eg.SolverStatus.Completed)
        self.assertTrue(lay.is_all_finite())


if __name__ == "__main__":
    unittest.main()
