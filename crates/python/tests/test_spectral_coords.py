from __future__ import annotations

import math
import types
import unittest
from collections.abc import Callable
from typing import Any

import egraph as eg
import numpy as np


def _path_graph(n: int) -> eg.Graph:
    edges = [(i, i + 1) for i in range(n - 1)]
    return eg.Graph.from_edges(n, edges, directed=False, sanitize=True)


class TestSpectralCoords(unittest.TestCase):
    def assert_no_panic_raises(
        self,
        expected: tuple[type[BaseException], ...],
        fn: Callable[[], Any],
    ) -> None:
        with self.assertRaises(expected) as ctx:
            fn()
        self.assertNotIn("PanicException", type(ctx.exception).__name__)

    def test_spectral_filter_and_config_builders(self) -> None:
        f_koren = eg.SpectralFilter.koren()
        f_res = eg.SpectralFilter.resistance()
        f_bf = eg.SpectralFilter.biharmonic_fractional(1.5, 0.2)
        f_dm = eg.SpectralFilter.diffusion_map(2.0)

        self.assertEqual(f_koren.kind, "koren")
        self.assertIsNone(f_koren.alpha)
        self.assertIsNone(f_koren.c_tau)
        self.assertIsNone(f_koren.time)
        self.assertEqual(f_res.kind, "resistance")
        self.assertEqual(f_bf.kind, "biharmonic_fractional")
        self.assertEqual(f_bf.alpha, 1.5)
        self.assertEqual(f_bf.c_tau, 0.2)
        self.assertEqual(f_dm.kind, "diffusion_map")
        self.assertEqual(f_dm.time, 2.0)
        self.assertEqual(f_koren, eg.SpectralFilter.koren())
        self.assertNotEqual(f_koren, f_res)
        self.assertIn("SpectralFilter", repr(f_bf))

        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.SpectralFilter.biharmonic_fractional(0.0, 0.1),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.SpectralFilter.biharmonic_fractional(1.0, -0.1),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.SpectralFilter.diffusion_map(-1.0),
        )
        self.assert_no_panic_raises(
            (eg.NonFiniteValueError,),
            lambda: eg.SpectralFilter.diffusion_map(float("nan")),
        )

        cfg = eg.SpectralCoordsConfig()
        self.assertEqual(cfg.num_modes, 8)
        self.assertEqual(cfg.filter, eg.SpectralFilter.resistance())
        self.assertAlmostEqual(cfg.zero_tol, 1e-8)
        self.assertAlmostEqual(cfg.eps, 1e-9)
        self.assertTrue(cfg.apply_deg_inv_sqrt)
        self.assertFalse(cfg.include_trivial_mode)
        self.assertFalse(cfg.scale_one_hop_median)

        cfg_b = (
            cfg.with_num_modes(4)
            .with_filter(f_bf)
            .with_zero_tol(1e-6)
            .with_eps(1e-7)
            .with_apply_deg_inv_sqrt(False)
            .with_include_trivial_mode(True)
            .with_scale_one_hop_median(True)
        )
        self.assertEqual(cfg.num_modes, 8)
        self.assertEqual(cfg_b.num_modes, 4)
        self.assertEqual(cfg_b.filter, f_bf)
        self.assertAlmostEqual(cfg_b.zero_tol, 1e-6)
        self.assertAlmostEqual(cfg_b.eps, 1e-7)
        self.assertFalse(cfg_b.apply_deg_inv_sqrt)
        self.assertTrue(cfg_b.include_trivial_mode)
        self.assertTrue(cfg_b.scale_one_hop_median)

        cfg_mut = eg.SpectralCoordsConfig()
        cfg_mut.num_modes = 4
        cfg_mut.filter = f_bf
        cfg_mut.zero_tol = 1e-6
        cfg_mut.eps = 1e-7
        cfg_mut.apply_deg_inv_sqrt = False
        cfg_mut.include_trivial_mode = True
        cfg_mut.scale_one_hop_median = True
        self.assertEqual(cfg_mut, cfg_b)
        self.assertIn("SpectralCoordsConfig(", repr(cfg_mut))

        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.SpectralCoordsConfig(num_modes=0),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: cfg_mut.with_zero_tol(-1e-3),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: cfg_mut.with_eps(0.0),
        )

    def test_from_eigenpairs_filters_scaling_and_layouts(self) -> None:
        g = _path_graph(12)
        eig_lanczos = eg.smallest_laplacian_eigenpairs(g, n_modes=5, tol=1e-8, max_iterations=300, seed=42)
        lambdas, vecs, inv_sqrt_deg, _ = eig_lanczos
        l1 = float(lambdas[0])
        l2 = float(lambdas[2])
        bf = eg.SpectralFilter.biharmonic_fractional(1.5, 0.2)
        dm = eg.SpectralFilter.diffusion_map(2.0)

        expected_cases = [
            (eg.SpectralFilter.koren(), 1.0, 1.0),
            (eg.SpectralFilter.resistance(), l1 ** -0.5, l2 ** -0.5),
            (bf, (l1 ** 1.5 + 0.2 * l1) ** -0.5, (l2 ** 1.5 + 0.2 * l1) ** -0.5),
            (dm, math.exp(-2.0 * l1), math.exp(-2.0 * l2)),
        ]
        for filt, w0, w2 in expected_cases:
            cfg = eg.SpectralCoordsConfig(
                num_modes=4, filter=filt, scale_one_hop_median=True
            )
            sc = eg.SpectralCoords.from_eigenpairs(eig_lanczos, graph=g, config=cfg)
            self.assertEqual(sc.num_nodes, 12)
            self.assertEqual(len(sc), 12)
            self.assertEqual(sc.dim, 4)
            self.assertEqual(sc.coords.shape, (12, 4))
            self.assertEqual(sc.coords.dtype, np.float64)
            self.assertEqual(sc.row(0).shape, (4,))
            np.testing.assert_allclose(sc.row(0), sc.coords[0])

            rep = sc.report
            self.assertEqual(rep.num_nodes, 12)
            self.assertEqual(rep.requested_modes, 4)
            self.assertEqual(rep.used_modes, 4)
            self.assertAlmostEqual(float(rep.filter_weights[0]), w0, places=12)
            self.assertAlmostEqual(float(rep.filter_weights[2]), w2, places=12)
            self.assertIsNotNone(rep.raw_one_hop_median)
            self.assertGreater(rep.applied_scale, 0.0)
            self.assertIn("applied_scale", rep)
            self.assertEqual(rep["used_modes"], 4)
            self.assertEqual(set(rep.keys()), set(rep.to_dict().keys()))

            lengths = sorted(sc.distance(u, u + 1) for u in range(11))
            self.assertAlmostEqual(lengths[5], 1.0, places=12)
            self.assertAlmostEqual(sc.squared_distance(0, 1), sc.distance(0, 1) ** 2, places=12)

            lay2d = sc.to_layout_2d()
            self.assertEqual(lay2d.num_nodes, 12)
            np.testing.assert_allclose(lay2d.coords(), sc.coords[:, :2], atol=1e-12)
            lay2d_f32 = sc.to_layout_2d(dtype=eg.Dtype.Float32)
            self.assertEqual(lay2d_f32.dtype, eg.Dtype.Float32)

            laynd = sc.to_layout_nd()
            self.assertEqual(laynd.num_nodes, 12)
            self.assertEqual(laynd.dims, 4)
            np.testing.assert_allclose(laynd.coords(), sc.coords, atol=1e-12)
            laynd_f32 = sc.to_layout_nd(dtype=eg.Dtype.Float32)
            self.assertEqual(laynd_f32.dtype, eg.Dtype.Float32)

        # Accepts AMG eigenpairs, 3-tuple, 2-tuple (with apply_deg_inv_sqrt=False), dict, and object
        eig_amg = eg.smallest_sym_laplacian_eigenpairs_amg(g, n_modes=4, seed=42)
        sc_amg = eg.SpectralCoords.from_eigenpairs(eig_amg)
        self.assertEqual(sc_amg.dim, 4)

        sc_3 = eg.SpectralCoords.from_eigenpairs((lambdas, vecs, inv_sqrt_deg))
        sc_dict = eg.SpectralCoords.from_eigenpairs(
            {"lambdas": lambdas, "vectors": vecs, "inv_sqrt_deg": inv_sqrt_deg}
        )
        sc_obj = eg.SpectralCoords.from_eigenpairs(
            types.SimpleNamespace(lambdas=lambdas, vectors=vecs, inv_sqrt_deg=inv_sqrt_deg)
        )
        np.testing.assert_array_equal(sc_3.coords, sc_dict.coords)
        np.testing.assert_array_equal(sc_3.coords, sc_obj.coords)

        cfg_no_deg = eg.SpectralCoordsConfig(num_modes=3, apply_deg_inv_sqrt=False)
        sc_2 = eg.SpectralCoords.from_eigenpairs((lambdas, vecs), config=cfg_no_deg)
        self.assertEqual(sc_2.dim, 3)

        # Trivial mode skipping vs inclusion
        lams_z = lambdas.copy()
        lams_z[0] = 0.0
        sc_skip = eg.SpectralCoords.from_eigenpairs(
            (lams_z, vecs, inv_sqrt_deg),
            config=eg.SpectralCoordsConfig(num_modes=4),
        )
        self.assertEqual(sc_skip.dim, 4)
        self.assertAlmostEqual(float(sc_skip.report.lambdas_used[0]), float(lambdas[1]))

        sc_keep = eg.SpectralCoords.from_eigenpairs(
            (lams_z, vecs, inv_sqrt_deg),
            config=eg.SpectralCoordsConfig(
                num_modes=4, include_trivial_mode=True, apply_deg_inv_sqrt=False
            ),
        )
        self.assertEqual(float(sc_keep.report.lambdas_used[0]), 0.0)
        self.assertAlmostEqual(
            float(sc_keep.coords[0, 0]),
            float(sc_keep.report.filter_weights[0] * vecs[0, 0]),
            places=12,
        )

        # Boundary n=0 / n=1 and dim=1 Layout2d zero-padding
        sc_one_mode = eg.SpectralCoords.from_eigenpairs(
            (lambdas, vecs, inv_sqrt_deg),
            config=eg.SpectralCoordsConfig(num_modes=1),
        )
        lay_pad = sc_one_mode.to_layout_2d()
        np.testing.assert_array_equal(lay_pad.coords()[:, 1], np.zeros(12))

        for n_empty in (0, 1):
            g_empty = eg.Graph.from_edges(n_empty, [], directed=False)
            eig_empty = eg.smallest_sym_laplacian_eigenpairs_amg(g_empty, n_modes=2, seed=42)
            sc_empty = eg.SpectralCoords.from_eigenpairs(eig_empty, graph=g_empty)
            self.assertEqual(sc_empty.num_nodes, n_empty)
            self.assertEqual(sc_empty.dim, 0)
            self.assertEqual(sc_empty.to_layout_2d().num_nodes, n_empty)
            self.assert_no_panic_raises(
                (eg.InvalidInputError,),
                lambda: sc_empty.to_layout_nd(),
            )

        # Fail-fast validation checks
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.SpectralCoords.from_eigenpairs((lambdas, vecs)),
        )
        self.assert_no_panic_raises(
            (eg.InvalidInputError,),
            lambda: eg.SpectralCoords.from_eigenpairs(
                eig_lanczos,
                config=eg.SpectralCoordsConfig(scale_one_hop_median=True),
            ),
        )
        self.assert_no_panic_raises(
            (eg.DimensionMismatchError,),
            lambda: eg.SpectralCoords.from_eigenpairs((lambdas[:2], vecs, inv_sqrt_deg)),
        )
        self.assert_no_panic_raises(
            (eg.DimensionMismatchError,),
            lambda: eg.SpectralCoords.from_eigenpairs(eig_lanczos, graph=_path_graph(6)),
        )
        self.assert_no_panic_raises((IndexError,), lambda: sc_3.row(100))
        self.assert_no_panic_raises((IndexError,), lambda: sc_3.distance(0, 100))
        self.assert_no_panic_raises((TypeError,), lambda: eg.SpectralCoords.from_eigenpairs(123))


if __name__ == "__main__":
    unittest.main()
