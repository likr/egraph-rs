"""Cross-target Python <-> WASM parity checks for conformal TsNet, IbUmap hub damping, AMG Davidson, and integer pivot builders."""

from __future__ import annotations

import pathlib
import time
from typing import Any

from parity.common import (
    check_array_close,
    make_grid_star_graph_spec,
    resolve_wasm_entries,
    run_node_json,
)


def run_cross_target_conformal_and_spectral_parity(
    eg: Any, wasm_pkg: pathlib.Path
) -> list[dict[str, Any]]:
    """Verify Python <-> WASM parity across all conformal TsNet, IbUmap damping, AMG Davidson, and pivot APIs."""
    import numpy as np

    if not hasattr(eg, "smallest_sym_laplacian_eigenpairs_amg"):
        return []
    if resolve_wasm_entries(wasm_pkg) is None:
        return []

    t0 = time.perf_counter()
    n, edges = make_grid_star_graph_spec()
    g = eg.Graph.from_edges(n, edges, directed=False, sanitize=True)

    pivots = [0, 7, 27, 56, 63, 64]
    dist_f64 = np.full((len(pivots), n), np.inf, dtype=np.float64)
    for k, p in enumerate(pivots):
        dist_f64[k, :] = eg.bfs_single_source(g, p)
    dist_u16 = np.where(np.isfinite(dist_f64), dist_f64, np.iinfo(np.uint16).max).astype(np.uint16)

    # 1. PivotMds.from_pivot_distances (u16) + PivotMdsReport
    pmds_layout_py, pmds_rep_py = eg.PivotMds.from_pivot_distances(
        dist_u16, target_std=1.0, seed=42, dtype=eg.Dtype.Float32
    ).generate_with_report()
    pmds_coords_py = pmds_layout_py.coords(copy=True).ravel()

    # 2. SgdSolver.ortmann_sparse_stress_from_pivots (u16)
    init_l2 = eg.Layout2d.init(n, seed=7, dtype=eg.Dtype.Float32)
    ort_py = eg.SgdSolver.ortmann_sparse_stress_from_pivots(
        g, pivots, dist_u16, iterations=12, seed=11, dtype=eg.Dtype.Float32
    )
    ort_l_py = init_l2.copy()
    ort_py.run(ort_l_py)
    ort_coords_py = ort_l_py.coords(copy=True).ravel()

    # 3. AMG-PCG Generalized Davidson Laplacian eigensolver + RdMds.from_eigenpairs
    amg_lams_py, amg_vecs_py, amg_inv_d_py, amg_dense_py = (
        eg.smallest_sym_laplacian_eigenpairs_amg(
            g, 4, shift=1e-4, tol=1e-4, max_iterations=40, seed=42
        )
    )
    rd_3d_py = (
        eg.RdMds.from_eigenpairs(
            amg_lams_py,
            amg_vecs_py,
            amg_inv_d_py,
            target=eg.TargetKind.Layout3d,
            seed=42,
            dtype=eg.Dtype.Float32,
        )
        .generate()
        .coords(copy=True)
        .ravel()
    )
    rd_nd_py = (
        eg.RdMds.from_eigenpairs(
            amg_lams_py,
            amg_vecs_py,
            None,
            target=eg.TargetKind.LayoutNd,
            dims=2,
            degree_normalize=False,
            target_std=1.0,
            seed=42,
            dtype=eg.Dtype.Float32,
        )
        .generate()
        .coords(copy=True)
        .ravel()
    )

    # 4. IbUmap hub damping + hub_eta
    probs = eg.graph_12hop_row_normalized_probabilities(g, max_2hop_per_node=16)
    umap_py = eg.IbUmapSolver.from_fuzzy_set(
        probs,
        backend=eg.FieldRepulsionBackend.Exact,
        iterations=6,
        hub_damping_mode=eg.IbUmapHubDamping.median_row_sum(),
        normalize_attraction_by_median_row_sum=True,
        repulsive_eps=0.1,
        seed=42,
        dtype=eg.Dtype.Float32,
    )
    umap_eta_py = umap_py.hub_eta
    umap_l_py = init_l2.copy()
    umap_py.run(umap_l_py)
    umap_coords_py = umap_l_py.coords(copy=True).ravel()

    # 5. Conformal TsNet (extract_1hop_tether_weights + UnifiedMetricAnchor + ScreenedCauchy & GeneralizedCauchy)
    tether_py = eg.extract_1hop_tether_weights(g, probs, degree_exponent=2.0)
    anchor_py = eg.UnifiedMetricAnchor.from_hop_pivots(
        n,
        pivots,
        dist_u16,
        num_anchor_pivots=5,
        weighting=eg.MetricAnchorWeighting.relative_long_range_gated(0.25, 2.0),
        soft_eps=1e-4,
    )
    stage_py = eg.TsNetStage(
        6,
        exaggeration=2.0,
        lambda_kl=1.0,
        lambda_c=0.0,
        lambda_metric=0.25,
        coercive_1hop=0.5,
        spring_1hop=0.1,
        spring_deadzone=0.2,
    )
    ts_lr = eg.tsnet_linear_lr(n, divisor=3.0)
    ts_screened_py = eg.TsNetSolver.from_probabilities_with_conformal(
        probs,
        [stage_py],
        edge_tether=tether_py,
        metric_anchor=anchor_py,
        repulsion_kernel=eg.FieldRepulsionKernel.screened_cauchy(0.35, min_screen=2.0),
        learning_rate=ts_lr,
        final_lr_floor=0.25,
        alpha_update_interval=2,
        backend=eg.TsNetBackend.LinearFft,
        seed=42,
        dtype=eg.Dtype.Float32,
    )
    ts_scr_l_py = init_l2.copy()
    ts_screened_py.run(ts_scr_l_py)
    ts_scr_coords_py = ts_scr_l_py.coords(copy=True).ravel()

    ts_gamma_py = eg.TsNetSolver.from_probabilities_with_conformal(
        probs,
        [stage_py],
        edge_tether=tether_py,
        metric_anchor=anchor_py,
        repulsion_kernel=eg.FieldRepulsionKernel.generalized_cauchy(1.5),
        learning_rate=ts_lr,
        final_lr_floor=0.25,
        alpha_update_interval=2,
        backend=eg.TsNetBackend.LinearFft,
        seed=42,
        dtype=eg.Dtype.Float32,
    )
    ts_gam_l_py = init_l2.copy()
    ts_gamma_py.run(ts_gam_l_py)
    ts_gam_coords_py = ts_gam_l_py.coords(copy=True).ravel()

    # 6. u8 254/255 saturation/unreachable sentinel parity on a disconnected graph.
    disc_n = 8
    disc_edges = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
    g_disc = eg.Graph.from_edges(disc_n, disc_edges, directed=False, sanitize=True)
    disc_pivots = [0, 4]
    disc_u8 = np.array(
        [
            [0, 1, 2, 254, 255, 255, 255, 255],
            [255, 255, 255, 255, 0, 1, 2, 254],
        ],
        dtype=np.uint8,
    )
    disc_init = eg.Layout2d.init(disc_n, seed=19, dtype=eg.Dtype.Float32)
    disc_pm_l_py, disc_pm_rep_py = eg.PivotMds.from_pivot_distances(
        disc_u8, target_std=1.0, seed=42, dtype=eg.Dtype.Float32
    ).generate_with_report()
    disc_ort_py = eg.SgdSolver.ortmann_sparse_stress_from_pivots(
        g_disc, disc_pivots, disc_u8, iterations=10, seed=11, dtype=eg.Dtype.Float32
    )
    disc_ort_l_py = disc_init.copy()
    disc_ort_py.run(disc_ort_l_py)
    disc_anchor_py = eg.UnifiedMetricAnchor.from_hop_pivots(
        disc_n, disc_pivots, disc_u8, soft_eps=1e-4
    )

    spec_payload = {
        "n": n,
        "edges": [int(v) for edge in edges for v in edge],
        "pivots": pivots,
        "dist_u16": [int(v) for v in dist_u16.ravel()],
        "amg_lams": [float(v) for v in amg_lams_py.ravel()],
        "amg_vecs": [float(v) for v in amg_vecs_py.ravel()],
        "amg_inv_d": [float(v) for v in amg_inv_d_py.ravel()],
        "init_coords": [float(v) for v in init_l2.coords(copy=True).ravel()],
        "disc_n": disc_n,
        "disc_edges": [int(v) for edge in disc_edges for v in edge],
        "disc_pivots": disc_pivots,
        "disc_u8": [int(v) for v in disc_u8.ravel()],
        "disc_init_coords": [float(v) for v in disc_init.coords(copy=True).ravel()],
    }

    node_body = """
const g = mod.Graph.fromEdgeList(spec.n, new Uint32Array(spec.edges));
const pivots = new Uint32Array(spec.pivots);
const distU16 = new Uint16Array(spec.dist_u16);
const initL = mod.Layout2d.fromCoords(new Float32Array(spec.init_coords));

const pmRes = mod.PivotMds.fromPivotDistances(distU16, spec.n, pivots.length, {
  targetStd: 1.0,
  seed: 42,
}).generateWithReport();
const pmCoords = Array.from(pmRes.layout().coordsView());
const pmRep = pmRes.report();

const ort = mod.SgdSolver.ortmannSparseStressFromPivots(g, pivots, distU16, {
  iterations: 12,
  seed: 11,
});
const ortL = initL.copy();
ort.run(ortL);

const eig = mod.smallestSymLaplacianEigenpairsAmg(g, {
  nModes: 4,
  shift: 1e-4,
  tol: 1e-4,
  maxIterations: 40,
  seed: 42,
});
const rd3d = mod.RdMds.fromEigenpairs(
  new Float64Array(spec.amg_lams),
  new Float64Array(spec.amg_vecs),
  new Float64Array(spec.amg_inv_d),
  { target: mod.TargetKind.Layout3d, seed: 42 },
).generate();
const rdNd = mod.RdMds.fromEigenpairs(
  new Float64Array(spec.amg_lams),
  new Float64Array(spec.amg_vecs),
  {
    target: mod.TargetKind.LayoutNd,
    dims: 2,
    degreeNormalize: false,
    targetStd: 1.0,
    seed: 42,
  },
).generate();
const rdE2e = mod.RdMds.fromEigenpairs(eig.lambdas(), eig.vectors(), eig.invSqrtDeg(), {
  target: mod.TargetKind.Layout3d,
  seed: 42,
}).generate();
assert.equal(rdE2e.isAllFinite(), true);

const probs = mod.graph12hopRowNormalizedProbabilities(g, { max2hopPerNode: 16 });
const umap = mod.IbUmapSolver.fromFuzzySet(probs, {
  backend: mod.FieldRepulsionBackend.Exact,
  iterations: 6,
  hubDampingMode: mod.IbUmapHubDamping.medianRowSum(),
  normalizeAttractionByMedianRowSum: true,
  repulsiveEps: 0.1,
  seed: 42,
});
const umapL = initL.copy();
umap.run(umapL);

const tether = mod.extract1hopTetherWeights(g, probs, { degreeExponent: 2.0 });
const anchor = mod.UnifiedMetricAnchor.fromHopPivots(spec.n, pivots, distU16, {
  numAnchorPivots: 5,
  weighting: mod.MetricAnchorWeighting.relativeLongRangeGated(0.25, 2.0),
  softEps: 1e-4,
});
const stage = new mod.TsNetStage(6, {
  exaggeration: 2.0,
  lambdaKl: 1.0,
  lambdaC: 0.0,
  lambdaMetric: 0.25,
  coercive1hop: 0.5,
  spring1hop: 0.1,
  springDeadzone: 0.2,
});
const tsLr = mod.tsnetLinearLr(spec.n, 3.0);
const tsScr = mod.TsNetSolver.fromProbabilitiesWithConformal(probs, [stage], tether, anchor, {
  backend: mod.TsNetBackend.LinearFft,
  repulsionKernel: mod.FieldRepulsionKernel.screenedCauchy(0.35, 2.0),
  learningRate: tsLr,
  finalLrFloor: 0.25,
  alphaUpdateInterval: 2,
  seed: 42,
});
const tsScrL = initL.copy();
tsScr.run(tsScrL);

const tsGam = mod.TsNetSolver.fromProbabilitiesWithConformal(probs, [stage], tether, anchor, {
  backend: mod.TsNetBackend.LinearFft,
  repulsionKernel: mod.FieldRepulsionKernel.generalizedCauchy(1.5),
  learningRate: tsLr,
  finalLrFloor: 0.25,
  alphaUpdateInterval: 2,
  seed: 42,
});
const tsGamL = initL.copy();
tsGam.run(tsGamL);

const gDisc = mod.Graph.fromEdgeList(spec.disc_n, new Uint32Array(spec.disc_edges));
const discPivots = new Uint32Array(spec.disc_pivots);
const discU8 = new Uint8Array(spec.disc_u8);
const discInitL = mod.Layout2d.fromCoords(new Float32Array(spec.disc_init_coords));
const discPmRes = mod.PivotMds.fromPivotDistances(discU8, spec.disc_n, discPivots.length, {
  targetStd: 1.0,
  seed: 42,
}).generateWithReport();
const discOrt = mod.SgdSolver.ortmannSparseStressFromPivots(gDisc, discPivots, discU8, {
  iterations: 10,
  seed: 11,
});
const discOrtL = discInitL.copy();
discOrt.run(discOrtL);
const discAnchor = mod.UnifiedMetricAnchor.fromHopPivots(spec.disc_n, discPivots, discU8, {
  softEps: 1e-4,
});

console.log(JSON.stringify({
  pm_coords: pmCoords,
  pm_eigs: Array.from(pmRep.eigenvalues()),
  pm_emb2d: pmRep.embeddability2d,
  pm_evr2: pmRep.explainedVarianceRatio(2),
  ort_coords: Array.from(ortL.coordsView()),
  amg_lams: Array.from(eig.lambdas()),
  amg_inv_d: Array.from(eig.invSqrtDeg()),
  amg_dense: eig.usedDenseFallback,
  rd_3d_coords: Array.from(rd3d.coordsView()),
  rd_nd_coords: Array.from(rdNd.coordsView()),
  umap_eta: Array.from(umap.hubEta()),
  umap_coords: Array.from(umapL.coordsView()),
  tether: Array.from(tether),
  anchor_weights: Array.from(anchor.weights()),
  anchor_active_frac: anchor.activeFraction,
  anchor_sum_wd2: anchor.sumWd2,
  ts_scr_coords: Array.from(tsScrL.coordsView()),
  ts_gam_coords: Array.from(tsGamL.coordsView()),
  disc_pm_coords: Array.from(discPmRes.layout().coordsView()),
  disc_pm_eigs: Array.from(discPmRes.report().eigenvalues()),
  disc_ort_coords: Array.from(discOrtL.coordsView()),
  disc_anchor_weights: Array.from(discAnchor.weights()),
  disc_anchor_dists: Array.from(discAnchor.pivotDistances()),
  disc_anchor_active: discAnchor.activeFraction,
}));
"""

    wasm_data = run_node_json(wasm_pkg, node_body, spec_payload)

    check_array_close("xtarget.pmds_from_pivots.coords", pmds_coords_py, wasm_data["pm_coords"], tol=1e-4)
    check_array_close("xtarget.pmds_from_pivots.eigs", pmds_rep_py.eigenvalues, wasm_data["pm_eigs"], tol=1e-9)
    assert abs(float(pmds_rep_py.embeddability_2d) - float(wasm_data["pm_emb2d"])) < 1e-12
    assert abs(float(pmds_rep_py.explained_variance_ratio(2)) - float(wasm_data["pm_evr2"])) < 1e-12

    check_array_close("xtarget.ortmann_from_pivots.coords", ort_coords_py, wasm_data["ort_coords"], tol=1e-4)

    check_array_close("xtarget.amg_davidson.lambdas", amg_lams_py, wasm_data["amg_lams"], tol=1e-6)
    check_array_close("xtarget.amg_davidson.inv_sqrt_deg", amg_inv_d_py, wasm_data["amg_inv_d"], tol=1e-12)
    assert bool(amg_dense_py) == bool(wasm_data["amg_dense"])
    check_array_close("xtarget.rd_mds.from_eigenpairs_3d", rd_3d_py, wasm_data["rd_3d_coords"], tol=1e-5)
    check_array_close("xtarget.rd_mds.from_eigenpairs_nd", rd_nd_py, wasm_data["rd_nd_coords"], tol=1e-5)

    check_array_close("xtarget.ib_umap.hub_eta", umap_eta_py, wasm_data["umap_eta"], tol=1e-12)
    check_array_close("xtarget.ib_umap.coords", umap_coords_py, wasm_data["umap_coords"], tol=1e-3)

    check_array_close("xtarget.conformal.tether", tether_py, wasm_data["tether"], tol=1e-6)
    check_array_close("xtarget.conformal.anchor_weights", anchor_py.weights, wasm_data["anchor_weights"], tol=1e-6)
    assert abs(float(anchor_py.active_fraction) - float(wasm_data["anchor_active_frac"])) < 1e-12
    assert abs(float(anchor_py.sum_wd2) - float(wasm_data["anchor_sum_wd2"])) < 1e-9
    check_array_close("xtarget.conformal.ts_screened", ts_scr_coords_py, wasm_data["ts_scr_coords"], tol=1e-3)
    check_array_close("xtarget.conformal.ts_gamma", ts_gam_coords_py, wasm_data["ts_gam_coords"], tol=1e-3)

    check_array_close(
        "xtarget.u8_sentinel.pmds_coords",
        disc_pm_l_py.coords(copy=True).ravel(),
        wasm_data["disc_pm_coords"],
        tol=1e-4,
    )
    check_array_close(
        "xtarget.u8_sentinel.pmds_eigs",
        disc_pm_rep_py.eigenvalues,
        wasm_data["disc_pm_eigs"],
        tol=1e-9,
    )
    check_array_close(
        "xtarget.u8_sentinel.ortmann_coords",
        disc_ort_l_py.coords(copy=True).ravel(),
        wasm_data["disc_ort_coords"],
        tol=1e-4,
    )
    check_array_close(
        "xtarget.u8_sentinel.anchor_weights",
        disc_anchor_py.weights,
        wasm_data["disc_anchor_weights"],
        tol=1e-6,
    )
    check_array_close(
        "xtarget.u8_sentinel.anchor_dists",
        disc_anchor_py.pivot_distances,
        wasm_data["disc_anchor_dists"],
        tol=1e-6,
    )
    assert abs(float(disc_anchor_py.active_fraction) - float(wasm_data["disc_anchor_active"])) < 1e-12

    return [
        {
            "case": "cross_target_conformal_and_spectral_py_vs_wasm",
            "status": "pass",
            "elapsed_sec": time.perf_counter() - t0,
        }
    ]
