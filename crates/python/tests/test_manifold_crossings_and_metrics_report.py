from __future__ import annotations

import math
import unittest
from collections.abc import Callable
from typing import Any

import egraph as eg
import numpy as np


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


class TestManifoldCrossingsAndMetricsReport(unittest.TestCase):
    def assert_no_panic_raises(
        self,
        expected: tuple[type[BaseException], ...],
        fn: Callable[[], Any],
    ) -> None:
        with self.assertRaises(expected) as ctx:
            fn()
        self.assertNotIn("PanicException", type(ctx.exception).__name__)

    def test_manifold_lorentz_scale_aspect_torus_and_crossings(self) -> None:
        # Hyperbolic Lorentz + conversion to Poincare + Lorentz/Poincare functions
        mlor = eg.ManifoldLayout2d.hyperbolic_lorentz(4, dtype=eg.Dtype.Float64)
        self.assertEqual(mlor.kind, eg.ManifoldKind.HyperbolicLorentz)
        mlor.set_point(0, 0.0, 0.0)
        mlor.set_point(1, 0.4, 0.2)
        view = mlor.coords(copy=False)
        self.assertEqual(view.shape, (4, 2))
        mpoin = mlor.to_poincare_layout()
        self.assertEqual(mpoin.kind, eg.ManifoldKind.HyperbolicPoincare)

        px, py = eg.lorentz_to_poincare_point(0.4, 0.2)
        self.assertLess(math.hypot(px, py), 1.0)
        self.assertGreater(eg.lorentz_distance(0.0, 0.0, 0.4, 0.2), 0.0)
        ex, ey = eg.lorentz_exp_map(0.0, 0.0, 0.3, -0.2)
        lx, ly = eg.lorentz_log_map(0.0, 0.0, ex, ey)
        self.assertAlmostEqual(lx, 0.3, places=6)
        self.assertAlmostEqual(ly, -0.2, places=6)
        mx, my = eg.lorentz_einstein_midpoint([0.1, -0.1], [0.2, -0.2])
        self.assertAlmostEqual(math.hypot(mx, my), 0.0, places=6)
        pmx, pmy = eg.poincare_einstein_midpoint([0.1, -0.1], [0.2, -0.2])
        self.assertAlmostEqual(math.hypot(pmx, pmy), 0.0, places=6)

        # Scale, aspect, metric(), rescale_geodesic, set_torus_extents
        m_tor = eg.ManifoldLayout2d.torus_2d(4)
        m_tor.set_scale(2.0)
        m_tor.set_aspect(1.5)
        self.assertAlmostEqual(m_tor.scale, 2.0)
        self.assertAlmostEqual(m_tor.aspect, 1.5)
        self.assertEqual(m_tor.metric(), (2.0, 1.5))
        m_tor.set_torus_extents(1.0, 1.0)
        m_tor.rescale_geodesic(3.0)
        self.assertAlmostEqual(m_tor.scale, 3.0)

        # Torus spectral init, auto pan, segments & extended crossing fields
        g_t = eg.generate_torus_grid(3, 3)
        m_t = eg.ManifoldLayout2d.torus_spectral_phase_init(g_t, seed=42)
        m_pan = m_t.torus_auto_pan(g_t)
        self.assertEqual(len(m_pan), 9)
        segs = eg.torus_edge_segments(0.9, 0.1, 0.1, 0.9)
        self.assertEqual(segs.ndim, 2)
        self.assertEqual(segs.shape[1], 4)
        lsegs = eg.torus_layout_edge_segments(g_t, m_pan)
        self.assertGreaterEqual(len(lsegs), g_t.num_edges)

        g_x = eg.Graph.from_edges(4, [(0, 2), (1, 3)], directed=False)
        m_tx = eg.ManifoldLayout2d.from_coords(
            eg.ManifoldKind.Torus2d, [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
        )
        self.assertEqual(eg.torus_crossing_number(g_x, m_tx), 1)
        x_tor = eg.crossing_edges_torus(g_x, m_tx)
        self.assertEqual(len(x_tor), 1)
        for key in ("edge_a", "edge_b", "u1", "v1", "u2", "v2", "angle_rad", "cos_sq"):
            self.assertIn(key, x_tor[0])

        # Spherical & hyperbolic crossing metrics
        m_sx = eg.ManifoldLayout2d.from_coords(
            eg.ManifoldKind.Spherical,
            [[0.0, 1.2], [1.0, 1.2], [0.5, 0.5], [0.5, 2.0]],
        )
        self.assertGreaterEqual(eg.spherical_crossing_number(g_x, m_sx), 0)
        self.assertIsInstance(eg.crossing_edges_spherical(g_x, m_sx), list)

        m_hx = eg.ManifoldLayout2d.from_coords(
            eg.ManifoldKind.HyperbolicPoincare,
            [[-0.4, -0.4], [0.4, -0.4], [0.4, 0.4], [-0.4, 0.4]],
        )
        self.assertEqual(eg.hyperbolic_crossing_number(g_x, m_hx), 1)
        self.assertEqual(len(eg.crossing_edges_hyperbolic(g_x, m_hx)), 1)

        # Custom poincare_eps=1e-12 with set_point preserves r = 1 - 1e-8 (zero 1e-5 false crossings)
        g_boundary = eg.Graph.from_edges(4, [(0, 1), (2, 3)], directed=False)
        m_eps = eg.ManifoldLayout2d.hyperbolic_poincare(4, dtype=eg.Dtype.Float64)
        m_eps.set_poincare_eps(1e-12)
        r_outer = 1.0 - 1e-8
        th_outer = 2e-6
        r_inner = 1.0 - 5e-6
        th_inner = 1e-4
        m_eps.set_point(0, r_outer * math.cos(-th_outer), r_outer * math.sin(-th_outer))
        m_eps.set_point(1, r_outer * math.cos(th_outer), r_outer * math.sin(th_outer))
        m_eps.set_point(2, r_inner * math.cos(-th_inner), r_inner * math.sin(-th_inner))
        m_eps.set_point(3, r_inner * math.cos(th_inner), r_inner * math.sin(th_inner))
        eps_coords = m_eps.coords(copy=True)
        self.assertAlmostEqual(float(np.hypot(eps_coords[0, 0], eps_coords[0, 1])), r_outer, places=12)
        self.assertAlmostEqual(float(np.hypot(eps_coords[1, 0], eps_coords[1, 1])), r_outer, places=12)
        self.assertEqual(eg.hyperbolic_crossing_number(g_boundary, m_eps), 0)
        self.assertEqual(eg.crossing_edges_hyperbolic(g_boundary, m_eps), [])

    def test_all_49_metric_report_targets_details_and_c8_rta(self) -> None:
        g, labels = eg.generate_sbm_graph([4, 4], p_intra=0.9, p_inter=0.1, seed=42)
        l2 = eg.pivot_mds_init(g, num_pivots=6, min_degree=1, seed=42)
        l2_adj = l2.copy()
        eg.SgdSolver.full(g, iterations=10, seed=42).run(l2_adj)
        hw = np.full(8, 0.1, dtype=np.float64)
        hh = np.full(8, 0.1, dtype=np.float64)
        m_tor = eg.ManifoldLayout2d.from_layout(eg.ManifoldKind.Torus2d, l2_adj)

        all_targets = [
            eg.MetricTarget.ScaleNormalizedStress,
            eg.MetricTarget.SampledScaleNormalizedStress,
            eg.MetricTarget.CrossingNumber,
            eg.MetricTarget.CrossingEdges,
            eg.MetricTarget.CrossingAngle,
            eg.MetricTarget.SampledCrossingNumber,
            eg.MetricTarget.Crosslessness,
            eg.MetricTarget.SampledCrosslessness,
            eg.MetricTarget.NeighborhoodPreservation1Hop,
            eg.MetricTarget.NeighborhoodPreservation2Hop,
            eg.MetricTarget.SampledNp1,
            eg.MetricTarget.SampledNp2,
            eg.MetricTarget.GabrielGraphProperty,
            eg.MetricTarget.NodeResolution,
            eg.MetricTarget.RelativeNeighborhoodPreservation,
            eg.MetricTarget.GabrielGraphPreservation,
            eg.MetricTarget.AspectRatio,
            eg.MetricTarget.AngularResolution,
            eg.MetricTarget.MinimumAngle,
            eg.MetricTarget.MinimumAngleA1,
            eg.MetricTarget.LayoutDegeneracy,
            eg.MetricTarget.IdealEdgeLengths,
            eg.MetricTarget.PrismDistortion,
            eg.MetricTarget.AdjustedPatchNig,
            eg.MetricTarget.ClusterAreaFaithfulness,
            eg.MetricTarget.LandmarkStratifiedRta,
            eg.MetricTarget.DistanceConsistency,
            eg.MetricTarget.DistributionConsistency,
            eg.MetricTarget.ClassDensityMeasure,
            eg.MetricTarget.HistogramDensityMeasure,
            eg.MetricTarget.SepmeKnng,
            eg.MetricTarget.SepmeRng,
            eg.MetricTarget.SepmeGab,
            eg.MetricTarget.SepmeGong,
            eg.MetricTarget.NeighborhoodHit,
            eg.MetricTarget.SilhouetteScore,
            eg.MetricTarget.CalinskiHarabaszScore,
            eg.MetricTarget.DaviesBouldinScore,
            eg.MetricTarget.CqKmeansAri,
            eg.MetricTarget.CqKmeansAmi,
            eg.MetricTarget.CqHacHom,
            eg.MetricTarget.CqHacAmi,
            eg.MetricTarget.PairwiseDistanceOverlapError,
            eg.MetricTarget.SprawlterNn,
            eg.MetricTarget.NorMetrics,
        ]
        rep = eg.evaluate_metrics(
            g,
            l2_adj,
            all_targets,
            labels=labels,
            num_landmarks=4,
            min_degree=1,
            original_layout=l2,
            sprawlter_half_widths=hw,
            sprawlter_half_heights=hh,
            sepme_knng_k=2,
            neighborhood_hit_k=3,
        )
        self.assertIsInstance(rep, eg.MetricReport)
        self.assertGreaterEqual(len(rep), len(all_targets))
        for key in rep.keys():
            self.assertIn(key, rep)
            self.assertIsNotNone(getattr(rep, key))
        self.assertIsNotNone(rep.prism_sigma_dist)
        self.assertIsNotNone(rep.prism_sigma_disp)
        self.assertIsNotNone(rep.nor_oo_nni)
        self.assertIsNone(rep.geodesic_distortion)

        # Detailed MetricReport sub-reports (layout_degeneracy_detail & cluster_area_report)
        deg_detail = rep.layout_degeneracy_detail
        assert deg_detail is not None
        self.assertIsInstance(deg_detail, eg.LayoutDegeneracy)
        self.assertEqual(deg_detail, eg.layout_degeneracy(g, l2_adj))
        self.assertEqual(rep["layout_degeneracy_detail"], deg_detail)
        self.assertIn("layout_degeneracy_detail", rep)

        caf_report = rep.cluster_area_report
        assert caf_report is not None
        self.assertIsInstance(caf_report, eg.ClusterAreaReport)
        assert rep.cluster_area_faithfulness is not None
        self.assertAlmostEqual(caf_report.caf, rep.cluster_area_faithfulness, places=12)
        self.assertEqual(caf_report.num_clusters, 2)
        self.assertEqual(caf_report.num_nodes, 8)
        self.assertIsNone(caf_report.cluster_ids)
        self.assertIn("cluster_area_report", rep)
        self.assertIs(rep["cluster_area_report"].num_nodes, 8)
        rep_dict = rep.to_dict()
        self.assertEqual(rep_dict["layout_degeneracy_detail"], deg_detail)
        self.assertAlmostEqual(rep_dict["cluster_area_report"].caf, caf_report.caf, places=12)

        rep_m = eg.evaluate_metrics(
            g,
            m_tor,
            [
                eg.MetricTarget.GeodesicDistortion,
                eg.MetricTarget.TorusCrossingNumber,
                eg.MetricTarget.CrossingEdgesTorus,
            ],
        )
        self.assertIsNotNone(rep_m.geodesic_distortion)
        self.assertIsNotNone(rep_m.torus_crossing_number)
        self.assertIsNotNone(rep_m.crossing_edges_torus)
        self.assertIsNone(rep_m.layout_degeneracy_detail)
        self.assertIsNone(rep_m.cluster_area_report)
        self.assertAlmostEqual(rep_m["geodesic_distortion"], eg.geodesic_distortion(g, m_tor), places=12)

        # Standalone details & N-D / Manifold metrics
        self.assertIn("excess_duplicate_ratio", eg.layout_degeneracy(g, l2_adj))
        self.assertIn("near_collision_ratio", eg.layout_degeneracy(g, l2_adj))
        self.assertIn("nig", eg.adjusted_patch_nig_detail(l2_adj, labels))
        self.assertTrue(math.isfinite(eg.histogram_density_measure(l2_adj, labels, grid_size=32)))
        self.assertTrue(math.isfinite(eg.sprawlter_nn_radii(l2_adj, np.full(8, 0.1))))
        self.assertIn("normalized_stress", eg.scale_normalized_stress_detail(g, l2_adj))
        self.assertIn("normalized_stress", eg.sampled_scale_normalized_stress_detail(g, l2_adj, num_pivots=4))
        dmat = eg.all_pairs_bfs(g)
        self.assertIn("normalized_stress", eg.scale_normalized_stress_from_distances_detail(l2_adj, dmat))
        self.assertIn("normalized_stress", eg.scale_normalized_stress_from_pairs(l2_adj, [(0, 1, 1.0, 1.0)]))
        self.assertTrue(math.isfinite(eg.ideal_edge_lengths_from_distances(g, l2_adj, dmat)))
        self.assertTrue(math.isfinite(eg.ideal_edge_lengths_scaled(g, l2_adj, 1.0)))
        c_max = eg.max_crossing_pairs(g)
        self.assertGreater(c_max, 0)
        self.assertAlmostEqual(eg.crosslessness_from_count(g, 0.0), 1.0)

        # N-D and Manifold standalone metrics + C8 landmark_stratified_rta_from_landmarks
        lnd = eg.LayoutNd.init(8, 3, seed=7)
        self.assertTrue(math.isfinite(eg.scale_normalized_stress(g, lnd)))
        self.assertTrue(math.isfinite(eg.scale_normalized_stress(g, m_tor)))
        lm_ids = np.array([0, 4], dtype=np.uint32)
        lm_dists_f64 = dmat[:, lm_ids].astype(np.float64)
        lm_dists_f64[0, 1] = float("inf")
        for lay_any in (l2_adj, lnd, m_tor):
            r_c8 = eg.landmark_stratified_rta_from_landmarks(
                lay_any, lm_ids, lm_dists_f64, num_triplets=100, seed=42
            )
            self.assertGreaterEqual(r_c8["rta"], 0.0)

        # HyperbolicLorentz extreme-radius distance, geodesic_distortion, and Poincare boundary projection
        d160 = eg.lorentz_distance(1e160, 0.0, 1.0, 0.0)
        d200 = eg.lorentz_distance(1e200, 0.0, 1.0, 0.0)
        self.assertTrue(math.isfinite(d160) and d160 > 300.0)
        self.assertTrue(math.isfinite(d200) and d200 > 400.0)
        px, py = eg.lorentz_to_poincare_point(1.5e308, 1.5e308)
        self.assertGreater(px, 0.7)
        self.assertGreater(py, 0.7)
        self.assertAlmostEqual(math.hypot(px, py), 1.0 - 1e-5, places=10)

        g_pair = eg.Graph.from_edges(2, [(0, 1)], directed=False)
        ml_extreme = eg.ManifoldLayout2d.from_coords(
            eg.ManifoldKind.HyperbolicLorentz,
            np.array([[1e160, 0.0], [1.0, 0.0]], dtype=np.float64),
        )
        gd_extreme = eg.evaluate_metrics(
            g_pair, ml_extreme, [eg.MetricTarget.GeodesicDistortion]
        ).geodesic_distortion
        assert gd_extreme is not None
        self.assertTrue(math.isfinite(gd_extreme))
        self.assertAlmostEqual(gd_extreme, d160 - 1.0, places=9)

        ml_max = eg.ManifoldLayout2d.from_coords(
            eg.ManifoldKind.HyperbolicLorentz,
            np.array([[1.5e308, 1.5e308], [-1.5e308, 0.0]], dtype=np.float64),
        )
        poinc_max = ml_max.to_poincare_layout()
        coords_max = poinc_max.coords(copy=True)
        self.assertAlmostEqual(float(np.hypot(coords_max[0, 0], coords_max[0, 1])), 1.0 - 1e-5, places=10)
        self.assertAlmostEqual(float(coords_max[1, 0]), -(1.0 - 1e-5), places=10)

        # Extreme-radius lorentz_einstein_midpoint and rescale_geodesic distance preservation
        em_x, em_y = eg.lorentz_einstein_midpoint([1e160, 0.0], [0.0, 1e160])
        self.assertAlmostEqual(em_x, math.sqrt(0.5), places=12)
        self.assertAlmostEqual(em_y, math.sqrt(0.5), places=12)
        em_max_x, em_max_y = eg.lorentz_einstein_midpoint([1.5e308, 0.0], [1.5e308, 0.0])
        self.assertTrue(math.isfinite(em_max_x) and math.isfinite(em_max_y))
        self.assertAlmostEqual(em_max_x / 1e153, 7.282376575609851, places=10)
        self.assertAlmostEqual(em_max_y / 1e153, 7.282376575609851, places=10)

        ml_off = eg.ManifoldLayout2d.from_coords(
            eg.ManifoldKind.HyperbolicLorentz,
            np.array([[1e160, 0.0], [1e160, 1e155]], dtype=np.float64),
        )
        d_before = ml_off.geodesic_distance(0, 1)
        self.assertAlmostEqual(d_before, 713.8013788281291, places=8)
        ml_off.rescale_geodesic(100.0)
        d_after = ml_off.geodesic_distance(0, 1)
        self.assertAlmostEqual(d_after, d_before, places=6)

        # Extreme-radius lorentz_log_map & rescale_geodesic invariance regression checks
        vx_r, vy_r = eg.lorentz_log_map(1e20, 0.0, 1e41, 0.0)
        self.assertAlmostEqual(math.hypot(vx_r, vy_r), 48.35428695287496, places=10)
        self.assertGreater(vx_r, 48.0)
        for coords, new_scale, expected_d in (
            ([[1.5e308, 1.5e308], [0.0, 0.0]], 10.0, 710.6413945211141),
            ([[1e200, 0.0], [1e200, 1.0]], 3.0, 0.9624236501192069),
            ([[1e200, 5e49], [1e200, -5e49]], 3.0, 230.25850929940458),
            ([[1e200, 5e35], [1e200, -5e35]], 3.0, 165.78612669557128),
        ):
            ml_ext = eg.ManifoldLayout2d.from_coords(
                eg.ManifoldKind.HyperbolicLorentz, np.array(coords, dtype=np.float64)
            )
            d0 = ml_ext.geodesic_distance(0, 1)
            self.assertAlmostEqual(d0, expected_d, places=7)
            ml_ext.rescale_geodesic(new_scale)
            d1 = ml_ext.geodesic_distance(0, 1)
            self.assertAlmostEqual(d1, d0, places=7)


if __name__ == "__main__":
    unittest.main()
