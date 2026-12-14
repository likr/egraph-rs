"""Cross-target Python <-> WASM parity for SpectralCoords, conformal factorized TsNet, and 2-hop weighting/exact-first probing."""

from __future__ import annotations

import pathlib
import time
from typing import Any

from parity.common import (
    assert_non_panic_error,
    check_array_close,
    make_asymmetric_coords,
    make_grid_edges,
    resolve_wasm_entries,
    run_node_json,
)


def _make_triangle_bridge_edges() -> tuple[int, list[tuple[int, int]]]:
    """Build 10-node graph (K6 + 4 leaves on node 5) where pot(0..4)=24 > cap=8 >= |H2(u)|."""
    edges: list[tuple[int, int]] = []
    for i in range(6):
        for j in range(i + 1, 6):
            edges.append((i, j))
    for leaf in (6, 7, 8, 9):
        edges.append((5, leaf))
    return 10, edges


def run_cross_target_spectral_coords_and_conformal_rn_parity(
    eg: Any, wasm_pkg: pathlib.Path
) -> list[dict[str, Any]]:
    """Verify Python <-> WASM parity for SpectralCoords, conformal factorized TsNet, and 2-hop weighting."""
    import numpy as np

    if not hasattr(eg, "SpectralCoords") or not hasattr(eg, "TwoHopWeightingMode"):
        return []
    if resolve_wasm_entries(wasm_pkg) is None:
        return []

    t0 = time.perf_counter()

    # 1. Enum rename & TwoHopWeightingMode exact-first / empirical random walk
    assert int(eg.TwoHopScoringMode.UnnormalizedLogDegree) == 0
    assert not hasattr(eg.TwoHopScoringMode, "LegacyUnnorm")

    n_tri, tri_edges = _make_triangle_bridge_edges()
    g_tri = eg.Graph.from_edges(n_tri, tri_edges, directed=False, sanitize=True)

    sp_unc = eg.extract_sparse_1hop_2hop_pairs(g_tri, max_2hop_per_node=64, seed=42)
    sp_cap8 = eg.extract_sparse_1hop_2hop_pairs(g_tri, max_2hop_per_node=8, seed=42)
    knn_cap8 = eg.build_capped_12hop_knn(g_tri, max_2hop_per_node=8, seed=42)
    assert knn_cap8.stats["n_truncated_2hop"] == 0
    assert list(sp_unc.u2()) == list(sp_cap8.u2())
    assert list(sp_unc.v2()) == list(sp_cap8.v2())

    probs_uni_py = eg.graph_12hop_row_normalized_probabilities(
        g_tri,
        w2=0.5,
        max_2hop_per_node=8,
        two_hop_weighting=eg.TwoHopWeightingMode.Uniform,
        seed=42,
    )
    probs_emp_py = eg.graph_12hop_row_normalized_probabilities(
        g_tri,
        w2=0.5,
        max_2hop_per_node=8,
        two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
        seed=42,
    )
    assert not np.allclose(probs_uni_py.values(), probs_emp_py.values())

    assert_non_panic_error(
        "py/twohop_weighting_deg_ordered",
        lambda: eg.graph_12hop_row_normalized_probabilities(
            g_tri,
            max_2hop_per_node=4,
            mode=eg.TwoHopSamplingMode.DegreeOrderedHubSuppressed,
            two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
        ),
    )

    init_tri = np.array(make_asymmetric_coords(n_tri, scale=0.8), dtype=np.float32)
    l_rn_uni = eg.Layout2d.from_coords(init_tri)
    l_rn_emp = eg.Layout2d.from_coords(init_tri)
    eg.TsNetSolver.from_graph_row_normalized(
        g_tri,
        w2=0.5,
        max_2hop_per_node=8,
        two_hop_weighting=eg.TwoHopWeightingMode.Uniform,
        backend=eg.TsNetBackend.Exact,
        stage_iterations=(2, 2, 2),
        seed=42,
        dtype=eg.Dtype.Float32,
    ).run(l_rn_uni)
    eg.TsNetSolver.from_graph_row_normalized(
        g_tri,
        w2=0.5,
        max_2hop_per_node=8,
        two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
        backend=eg.TsNetBackend.Exact,
        stage_iterations=(2, 2, 2),
        seed=42,
        dtype=eg.Dtype.Float32,
    ).run(l_rn_emp)
    assert not np.allclose(l_rn_uni.coords(copy=True), l_rn_emp.coords(copy=True))

    l_preset_emp = eg.Layout2d.from_coords(init_tri)
    eg.TsNetSolver.rn_tsnet(
        g_tri,
        two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
        backend=eg.TsNetBackend.Exact,
        stage_iterations=(2, 2, 2),
        seed=42,
        dtype=eg.Dtype.Float32,
    ).run(l_preset_emp)

    # 2. Conformal factorized TsNetSolver constructors
    g20_edges = make_grid_edges(4, 5)
    g20 = eg.Graph.from_edges(20, g20_edges, directed=False, sanitize=True)
    init20 = np.array(make_asymmetric_coords(20, scale=0.8), dtype=np.float32)
    pivots = [0, 4, 10, 15, 19]
    piv_dists = np.vstack([eg.bfs_single_source(g20, p) for p in pivots])
    anchor_py = eg.UnifiedMetricAnchor.from_f64_pivots(20, pivots, piv_dists)
    stages_py = [
        eg.TsNetStage(3, exaggeration=2.0, lambda_c=0.1, lambda_metric=0.25),
        eg.TsNetStage(3, exaggeration=1.0, lambda_c=0.0, lambda_r=0.5, lambda_metric=0.15),
    ]
    s_conf_fn = eg.TsNetSolver.from_graph_row_normalized_with_conformal(
        g20,
        anchor_py,
        stages=stages_py,
        w2=0.5,
        max_2hop_per_node=8,
        two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
        repulsion_kernel=eg.FieldRepulsionKernel.generalized_cauchy(1.5),
        final_lr_floor=0.25,
        alpha_update_interval=2,
        backend=eg.TsNetBackend.LinearFft,
        seed=42,
        dtype=eg.Dtype.Float32,
    )
    assert s_conf_fn.probabilities_csr() is None
    probs20_ref = s_conf_fn.to_sparse_probabilities()
    s_conf_csr = eg.TsNetSolver.from_probabilities_with_conformal(
        probs20_ref,
        stages_py,
        metric_anchor=anchor_py,
        repulsion_kernel=eg.FieldRepulsionKernel.generalized_cauchy(1.5),
        final_lr_floor=0.25,
        alpha_update_interval=2,
        backend=eg.TsNetBackend.LinearFft,
        seed=42,
        dtype=eg.Dtype.Float32,
    )
    l_conf_fn = eg.Layout2d.from_coords(init20)
    l_conf_csr = eg.Layout2d.from_coords(init20)
    s_conf_fn.run(l_conf_fn)
    s_conf_csr.run(l_conf_csr)
    check_array_close(
        "py/conformal_factorized_vs_csr",
        l_conf_fn.coords(copy=True),
        l_conf_csr.coords(copy=True),
        1e-6,
    )

    l_rn_anchor = eg.Layout2d.from_coords(init20)
    eg.TsNetSolver.from_graph_row_normalized(
        g20,
        w2=0.5,
        max_2hop_per_node=8,
        two_hop_weighting=eg.TwoHopWeightingMode.EmpiricalRandomWalk,
        metric_anchor=anchor_py,
        backend=eg.TsNetBackend.Exact,
        stage_iterations=(2, 2, 2),
        seed=42,
        dtype=eg.Dtype.Float32,
    ).run(l_rn_anchor)

    assert_non_panic_error(
        "py/conformal_factorized_active_tether",
        lambda: eg.TsNetSolver.from_graph_row_normalized_with_conformal(
            g20, anchor_py, stages=[eg.TsNetStage(2, coercive_1hop=0.5)]
        ),
    )

    # 3. SpectralFilter, SpectralCoordsConfig, SpectralCoordsReport, SpectralCoords
    eig20 = eg.smallest_sym_laplacian_eigenpairs_amg(
        g20, n_modes=5, tol=1e-8, max_iterations=80, seed=42
    )
    sc_py: dict[str, dict[str, Any]] = {}
    for key, filt in (
        ("koren", eg.SpectralFilter.koren()),
        ("resistance", eg.SpectralFilter.resistance()),
        ("biharmonic", eg.SpectralFilter.biharmonic_fractional(1.5, 0.2)),
        ("diffusion", eg.SpectralFilter.diffusion_map(2.0)),
    ):
        cfg = eg.SpectralCoordsConfig(
            num_modes=4, filter=filt, scale_one_hop_median=True
        )
        sc = eg.SpectralCoords.from_eigenpairs(eig20, graph=g20, config=cfg)
        rep = sc.report
        sc_py[key] = {
            "coords": sc.coords.ravel(),
            "l2": sc.to_layout_2d(dtype=eg.Dtype.Float32).coords(copy=True).ravel(),
            "lnd": sc.to_layout_nd(dtype=eg.Dtype.Float32).coords(copy=True).ravel(),
            "num_nodes": int(rep.num_nodes),
            "requested_modes": int(rep.requested_modes),
            "used_modes": int(rep.used_modes),
            "lambdas_used": rep.lambdas_used,
            "filter_weights": rep.filter_weights,
            "raw_one_hop_median": float(rep.raw_one_hop_median or 0.0),
            "applied_scale": float(rep.applied_scale),
        }

    cfg_nodeg = eg.SpectralCoordsConfig(
        num_modes=3,
        filter=eg.SpectralFilter.diffusion_map(1.0),
        apply_deg_inv_sqrt=False,
        include_trivial_mode=True,
    )
    sc_nodeg = eg.SpectralCoords.from_eigenpairs(eig20, config=cfg_nodeg)
    sc_nodeg_coords = sc_nodeg.coords.ravel()
    assert sc_nodeg.report.raw_one_hop_median is None
    assert sc_nodeg.report.applied_scale == 1.0

    spec_payload = {
        "n_tri": n_tri,
        "tri_edges": [int(v) for edge in tri_edges for v in edge],
        "init_tri": [float(v) for v in init_tri.ravel()],
        "g20_edges": [int(v) for edge in g20_edges for v in edge],
        "init20": [float(v) for v in init20.ravel()],
        "pivots": pivots,
        "piv_dists": [float(v) for v in piv_dists.ravel()],
    }

    node_body = """
assert.equal(mod.TwoHopScoringMode.UnnormalizedLogDegree, 0);
assert.equal(mod.TwoHopScoringMode.LegacyUnnorm, undefined);

const gTri = mod.Graph.fromEdgeList(spec.n_tri, new Uint32Array(spec.tri_edges));
const initTri = new Float32Array(spec.init_tri);
const spUnc = mod.extractSparse1hop2hopPairs(gTri, 64, 42);
const spCap8 = mod.extractSparse1hop2hopPairs(gTri, 8, 42);
const knnCap8 = mod.buildCapped12hopKnn(gTri, 8, 42);
assert.equal(knnCap8.nTruncated2hop, 0);
assert.deepEqual(Array.from(spUnc.u2), Array.from(spCap8.u2));
assert.deepEqual(Array.from(spUnc.v2), Array.from(spCap8.v2));

const probsUni = mod.graph12hopRowNormalizedProbabilitiesWithOptions(gTri, {
  w2: 0.5, max2hopPerNode: 8, twoHopWeighting: mod.TwoHopWeightingMode.Uniform, seed: 42,
});
const probsEmp = mod.graph12hopRowNormalizedProbabilitiesWithOptions(gTri, {
  w2: 0.5, max2hopPerNode: 8, twoHopWeighting: mod.TwoHopWeightingMode.EmpiricalRandomWalk, seed: 42,
});
assertNonPanicError('wasm/twohop_weighting_deg_ordered', () =>
  mod.graph12hopRowNormalizedProbabilitiesWithOptions(gTri, {
    max2hopPerNode: 4,
    mode: mod.TwoHopSamplingMode.DegreeOrderedHubSuppressed,
    twoHopWeighting: mod.TwoHopWeightingMode.EmpiricalRandomWalk,
  })
);

const lRnUni = mod.Layout2d.fromCoords(initTri);
const lRnEmp = mod.Layout2d.fromCoords(initTri);
const sRnUni = mod.TsNetSolver.fromGraphRowNormalized(gTri, {
  w2: 0.5, max2hopPerNode: 8, twoHopWeighting: mod.TwoHopWeightingMode.Uniform,
  backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42,
});
const sRnEmp = mod.TsNetSolver.fromGraphRowNormalized(gTri, {
  w2: 0.5, max2hopPerNode: 8, twoHopWeighting: mod.TwoHopWeightingMode.EmpiricalRandomWalk,
  backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42,
});
sRnUni.run(lRnUni);
sRnEmp.run(lRnEmp);

const lPresetEmp = mod.Layout2d.fromCoords(initTri);
const sPresetEmp = mod.TsNetSolver.rnTsnet(gTri, {
  twoHopWeighting: mod.TwoHopWeightingMode.EmpiricalRandomWalk,
  backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42,
});
sPresetEmp.run(lPresetEmp);

const g20 = mod.Graph.fromEdgeList(20, new Uint32Array(spec.g20_edges));
const init20 = new Float32Array(spec.init20);
const anchor = mod.UnifiedMetricAnchor.fromF64Pivots(20, new Uint32Array(spec.pivots), new Float64Array(spec.piv_dists));
const stages = [
  new mod.TsNetStage(3, { exaggeration: 2.0, lambdaC: 0.1, lambdaMetric: 0.25 }),
  new mod.TsNetStage(3, { exaggeration: 1.0, lambdaC: 0.0, lambdaR: 0.5, lambdaMetric: 0.15 }),
];
const sConfFn = mod.TsNetSolver.fromGraphRowNormalizedWithConformal(g20, anchor, {
  stages,
  w2: 0.5,
  max2hopPerNode: 8,
  twoHopWeighting: mod.TwoHopWeightingMode.EmpiricalRandomWalk,
  repulsionKernel: mod.FieldRepulsionKernel.generalizedCauchy(1.5),
  finalLrFloor: 0.25,
  alphaUpdateInterval: 2,
  backend: mod.TsNetBackend.LinearFft,
  seed: 42,
});
assert.equal(sConfFn.probabilitiesCsr(), undefined);
const lConfFn = mod.Layout2d.fromCoords(init20);
sConfFn.run(lConfFn);

const lRnAnchor = mod.Layout2d.fromCoords(init20);
const sRnAnchor = mod.TsNetSolver.fromGraphRowNormalized(g20, {
  w2: 0.5,
  max2hopPerNode: 8,
  twoHopWeighting: mod.TwoHopWeightingMode.EmpiricalRandomWalk,
  metricAnchor: anchor,
  backend: mod.TsNetBackend.Exact,
  stageIterations: [2, 2, 2],
  seed: 42,
});
sRnAnchor.run(lRnAnchor);

assertNonPanicError('wasm/conformal_factorized_active_tether', () =>
  mod.TsNetSolver.fromGraphRowNormalizedWithConformal(g20, anchor, {
    stages: [new mod.TsNetStage(2, { coercive1hop: 0.5 })],
  })
);

const eig20 = mod.smallestSymLaplacianEigenpairsAmg(g20, {
  nModes: 5, tol: 1e-8, maxIterations: 80, seed: 42,
});
const filters = [
  ['koren', mod.SpectralFilter.koren()],
  ['resistance', mod.SpectralFilter.resistance()],
  ['biharmonic', mod.SpectralFilter.biharmonicFractional(1.5, 0.2)],
  ['diffusion', mod.SpectralFilter.diffusionMap(2.0)],
];
const scOut = {};
for (const [key, filt] of filters) {
  const cfg = new mod.SpectralCoordsConfig({ numModes: 4, filter: filt, scaleOneHopMedian: true });
  const sc = mod.SpectralCoords.fromEigenpairs(eig20, { graph: g20, config: cfg });
  const rep = sc.report;
  const l2 = sc.toLayout2d();
  const lnd = sc.toLayoutNd();
  scOut[key] = {
    coords: Array.from(sc.coords),
    l2: Array.from(l2.coordsView()),
    lnd: Array.from(lnd.coordsView()),
    numNodes: rep.numNodes,
    requestedModes: rep.requestedModes,
    usedModes: rep.usedModes,
    lambdasUsed: Array.from(rep.lambdasUsed),
    filterWeights: Array.from(rep.filterWeights),
    rawOneHopMedian: rep.rawOneHopMedian,
    appliedScale: rep.appliedScale,
  };
  lnd.free?.(); l2.free?.(); rep.free?.(); sc.free?.(); cfg.free?.(); filt.free?.();
}

const scNoDeg = mod.SpectralCoords.fromEigenpairs(eig20, {
  config: {
    numModes: 3,
    filter: { kind: 'diffusionMap', time: 1.0 },
    applyDegInvSqrt: false,
    includeTrivialMode: true,
  },
});
assert.equal(scNoDeg.report.rawOneHopMedian, undefined);
assert.equal(scNoDeg.report.appliedScale, 1.0);
const scNoDegCoords = Array.from(scNoDeg.coords);

const out = {
  spCap8U2: Array.from(spCap8.u2),
  spCap8V2: Array.from(spCap8.v2),
  probsUniVals: Array.from(probsUni.values()),
  probsEmpVals: Array.from(probsEmp.values()),
  rnUniCoords: Array.from(lRnUni.coordsView()),
  rnEmpCoords: Array.from(lRnEmp.coordsView()),
  presetEmpCoords: Array.from(lPresetEmp.coordsView()),
  confFnCoords: Array.from(lConfFn.coordsView()),
  rnAnchorCoords: Array.from(lRnAnchor.coordsView()),
  scOut,
  scNoDegCoords,
};

scNoDeg.free?.(); eig20.free?.();
lRnAnchor.free?.(); sRnAnchor.free?.(); lConfFn.free?.(); sConfFn.free?.();
for (const st of stages) st.free?.();
anchor.free?.(); g20.free?.();
lPresetEmp.free?.(); sPresetEmp.free?.(); lRnEmp.free?.(); sRnEmp.free?.();
lRnUni.free?.(); sRnUni.free?.(); probsEmp.free?.(); probsUni.free?.();
knnCap8.free?.(); spCap8.free?.(); spUnc.free?.(); gTri.free?.();

console.log(JSON.stringify(out));
"""
    ws = run_node_json(wasm_pkg, node_body, spec_payload)

    max_f32_diff = 0.0
    max_f64_diff = 0.0

    assert list(sp_cap8.u2()) == ws["spCap8U2"]
    assert list(sp_cap8.v2()) == ws["spCap8V2"]
    max_f64_diff = max(max_f64_diff, check_array_close("twohop_uniform/vals", probs_uni_py.values(), ws["probsUniVals"], 1e-12))
    max_f64_diff = max(max_f64_diff, check_array_close("twohop_empirical/vals", probs_emp_py.values(), ws["probsEmpVals"], 1e-12))

    max_f32_diff = max(max_f32_diff, check_array_close("tsnet_rn_uniform", l_rn_uni.coords(copy=True), ws["rnUniCoords"], 1e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("tsnet_rn_empirical", l_rn_emp.coords(copy=True), ws["rnEmpCoords"], 1e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("tsnet_preset_empirical", l_preset_emp.coords(copy=True), ws["presetEmpCoords"], 1e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("tsnet_conformal_factorized", l_conf_fn.coords(copy=True), ws["confFnCoords"], 5e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("tsnet_rn_metric_anchor", l_rn_anchor.coords(copy=True), ws["rnAnchorCoords"], 1e-4))

    for key, py_sc in sc_py.items():
        ws_sc = ws["scOut"][key]
        assert py_sc["num_nodes"] == ws_sc["numNodes"]
        assert py_sc["requested_modes"] == ws_sc["requestedModes"]
        assert py_sc["used_modes"] == ws_sc["usedModes"]
        max_f64_diff = max(max_f64_diff, check_array_close(f"spectral_coords/{key}/lambdas", py_sc["lambdas_used"], ws_sc["lambdasUsed"], 1e-10))
        max_f64_diff = max(max_f64_diff, check_array_close(f"spectral_coords/{key}/weights", py_sc["filter_weights"], ws_sc["filterWeights"], 1e-10))
        max_f64_diff = max(
            max_f64_diff,
            check_array_close(
                f"spectral_coords/{key}/scalars",
                [py_sc["raw_one_hop_median"], py_sc["applied_scale"]],
                [ws_sc["rawOneHopMedian"], ws_sc["appliedScale"]],
                1e-10,
            ),
        )
        max_f64_diff = max(max_f64_diff, check_array_close(f"spectral_coords/{key}/coords", py_sc["coords"], ws_sc["coords"], 1e-8))
        max_f32_diff = max(max_f32_diff, check_array_close(f"spectral_coords/{key}/l2", py_sc["l2"], ws_sc["l2"], 1e-5))
        max_f32_diff = max(max_f32_diff, check_array_close(f"spectral_coords/{key}/lnd", py_sc["lnd"], ws_sc["lnd"], 1e-5))

    max_f64_diff = max(max_f64_diff, check_array_close("spectral_coords/nodeg_trivial", sc_nodeg_coords, ws["scNoDegCoords"], 1e-8))

    return [{
        "case": "cross_target_spectral_coords_and_conformal_rn_py_vs_wasm",
        "status": "pass",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "max_f32_diff": round(max_f32_diff, 12),
        "max_f64_diff": round(max_f64_diff, 12),
    }]
