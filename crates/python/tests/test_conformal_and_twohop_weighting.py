from __future__ import annotations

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


class TestConformalAndTwoHopWeighting(unittest.TestCase):
    def assert_no_panic_raises(
        self,
        expected: tuple[type[BaseException], ...],
        fn: Callable[[], Any],
    ) -> None:
        with self.assertRaises(expected) as ctx:
            fn()
        self.assertNotIn("PanicException", type(ctx.exception).__name__)

    def test_exact_first_rw_and_two_hop_weighting_modes(self) -> None:
        # 5-clique + 2-hop leaf 5 via bridge 4: walk potential > 6 due to clique triangles,
        # yet unique 2-hop neighborhood size is <= 6 -> exact-first yields exact deterministic pairs.
        clique_edges = [(u, v) for u in range(5) for v in range(u + 1, 5)] + [(4, 5)]
        g_clq = eg.Graph.from_edges(6, clique_edges, directed=False, sanitize=True)
        sp_cap = eg.extract_sparse_1hop_2hop_pairs(g_clq, max_2hop_per_node=6, seed=11)
        sp_cap_other = eg.extract_sparse_1hop_2hop_pairs(g_clq, max_2hop_per_node=6, seed=99)
        np.testing.assert_array_equal(sp_cap.u2(), sp_cap_other.u2())
        np.testing.assert_array_equal(sp_cap.v2(), sp_cap_other.v2())
        self.assertEqual(sp_cap.num_2hop, 4)

        # TwoHopWeightingMode on graph_12hop_row_normalized_probabilities & build_row_normalized_12hop_probabilities
        g_multi = eg.Graph.from_edges(
            5,
            [(0, 1), (0, 2), (1, 3), (2, 3), (1, 4)],
            directed=False,
            sanitize=True,
        )
        p_uni = eg.graph_12hop_row_normalized_probabilities(
            g_multi, max_2hop_per_node=None, two_hop_weighting=eg.TwoHopWeightingMode.Uniform
        )
        p_emp = eg.graph_12hop_row_normalized_probabilities(
            g_multi,
            max_2hop_per_node=None,
            two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
        )
        self.assertAlmostEqual(float(np.sum(p_uni.values())), 1.0, places=12)
        self.assertAlmostEqual(float(np.sum(p_emp.values())), 1.0, places=12)
        self.assertFalse(np.allclose(p_uni.values(), p_emp.values()))

        p_b_emp = eg.build_row_normalized_12hop_probabilities(
            g_multi,
            max_2hop_per_node=None,
            two_hop_scoring=eg.TwoHopScoringMode.UnnormalizedLogDegree,
            two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
        )
        np.testing.assert_allclose(p_b_emp.values(), p_emp.values(), atol=1e-12)

        # Incompatible EmpiricalRandomWalk + DegreeOrderedHubSuppressed with finite cap must fail fast
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.build_row_normalized_12hop_probabilities(
                g_multi,
                max_2hop_per_node=2,
                sampling_mode=eg.TwoHopSamplingMode.DegreeOrderedHubSuppressed,
                two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
            ),
        )

    def test_conformal_row_normalized_and_twohop_weighting(self) -> None:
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
