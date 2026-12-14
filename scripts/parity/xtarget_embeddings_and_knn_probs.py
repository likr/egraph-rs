"""Cross-target Python <-> WASM parity checks for MDS/spectral embeddings and kNN probabilities."""

from __future__ import annotations

import pathlib
import time
from typing import Any

from parity.common import (
    check_array_close,
    make_grid_edges,
    resolve_wasm_entries,
    run_node_json,
)


def run_cross_target_embeddings_knn_probs_parity(
    eg: Any, wasm_pkg: pathlib.Path
) -> list[dict[str, Any]]:
    """Verify Python <-> WASM parity across CMDS, RD-MDS, resistance/diffusion embeddings, and kNN probs."""
    import numpy as np

    if not hasattr(eg, "classical_mds_2d"):
        return []
    if resolve_wasm_entries(wasm_pkg) is None:
        return []

    t0 = time.perf_counter()

    g16_edges = make_grid_edges(4, 4)
    g16 = eg.Graph.from_edges(16, g16_edges, directed=False, sanitize=True)
    cmds_py = eg.classical_mds_2d(g16, dtype=eg.Dtype.Float32)
    eg.normalize_layout_2d(cmds_py, target_std=1.0, seed=42)
    rob_py = eg.classical_mds_2d(g16, dtype=eg.Dtype.Float32)
    eg.robust_normalize_layout_2d(rob_py, target_std=1.5, quantile=0.95, seed=42)
    aniso_coords = np.array(
        [[-1000.0, -1.0], [-500.0, -0.5], [0.0, 0.0], [500.0, 0.5], [1000.0, 1.0], [1e6, 1e4]],
        dtype=np.float32,
    )
    per_axis_py = eg.Layout2d.from_coords(aniso_coords)
    eg.per_axis_robust_normalize_layout_2d(per_axis_py, target_std=1.5, quantile=0.75, seed=42)
    rd_py = eg.rd_mds(g16, dims=3, seed=42, dtype=eg.Dtype.Float32)
    res_coords_py, res_lams_py = eg.compute_resistance_embedding(g16, dim=3, seed=42)
    diff_coords_py, diff_lams_py = eg.compute_diffusion_embedding(g16, dim=3, t=1.0, seed=42)
    rep_in = np.array([[0.0, 3.0], [1.0, 2.0], [2.0, 1.0], [3.0, 0.0]], dtype=np.float64)
    rep_py = eg.representative_mds(rep_in, dims=2, dtype=eg.Dtype.Float32)
    rerank_py = eg.build_rerank_knn(diff_coords_py, k=4, search_mode=eg.RerankSearchMode.kdtree(2, 2))
    capped_res_py = eg.build_capped_12hop_knn(g16, max_2hop_per_node=4, seed=42)
    capped_knn_py = capped_res_py.knn
    capped_k2_py = capped_res_py.k2_deg
    assert capped_k2_py is not None
    capped_pairs_rw_py = eg.extract_sparse_1hop_2hop_pairs(
        g16, max_2hop_per_node=4, mode=eg.TwoHopSamplingMode.TwoStepRandomWalk, seed=42
    )
    assert len(capped_pairs_rw_py.u1()) * 2 + len(capped_pairs_rw_py.u2()) * 2 == capped_knn_py.nnz
    assert capped_res_py.stats["n_truncated_2hop"] > 0
    row_probs_py = eg.graph_row_normalized_probabilities(g16)
    row_probs12_py = eg.graph_12hop_row_normalized_probabilities(g16, w2=0.5, max_2hop_per_node=4, degree_beta=0.35, seed=42)
    row_probs12_rw_py = eg.graph_12hop_row_normalized_probabilities(
        g16, w2=0.5, max_2hop_per_node=4, degree_beta=0.35, mode=eg.TwoHopSamplingMode.TwoStepRandomWalk, seed=42
    )
    assert list(row_probs12_py.indices()) == list(row_probs12_rw_py.indices())
    assert list(row_probs12_py.values()) == list(row_probs12_rw_py.values())
    sampled_sns_strat_py = float(eg.sampled_scale_normalized_stress(g16, cmds_py, num_pivots=4, seed=42))
    sym_probs_py = eg.symmetrize_row_normalized(3, [0, 1, 2, 3], [1, 2, 0], [1.0, 1.0, 1.0])
    prio_py = eg.build_gumap_12hop_priority_csr(3, [0], [1], [1.0], [0, 1], [2, 2], [2.0, 2.0], tier2_margin=1.1)
    f1_py, f2_py, f3_py, floor_py = eg.apply_relative_distance_floor([1e-6, 1.0], [2.0], [4.0], eps_dist=1e-3, min_ratio=0.1)

    # Omitted-options default parity: graph_12hop_row_normalized_probabilities (max_2hop_per_node=256) & apply_relative_distance_floor
    n_hub = 301
    edges_hub = [(0, v) for v in range(1, n_hub)] + [(v, (v % 300) + 1) for v in range(1, n_hub)]
    g_hub = eg.Graph.from_edges(n_hub, edges_hub, directed=False, sanitize=True)
    hub_probs_def_py = eg.graph_12hop_row_normalized_probabilities(g_hub)
    hub_probs_exp_py = eg.graph_12hop_row_normalized_probabilities(
        g_hub,
        w2=0.5,
        max_2hop_per_node=256,
        degree_beta=0.0,
        mode=eg.TwoHopSamplingMode.TwoStepRandomWalk,
        max_bridge_degree=None,
        seed=42,
    )
    hub_probs_32_py = eg.graph_12hop_row_normalized_probabilities(g_hub, max_2hop_per_node=32)
    hub_probs_unc_py = eg.graph_12hop_row_normalized_probabilities(g_hub, max_2hop_per_node=None)
    hub_probs_deg_py = eg.graph_12hop_row_normalized_probabilities(
        g_hub, max_2hop_per_node=256, mode=eg.TwoHopSamplingMode.DegreeOrderedHubSuppressed
    )
    assert list(hub_probs_def_py.indptr()) == list(hub_probs_exp_py.indptr())
    assert list(hub_probs_def_py.indices()) == list(hub_probs_exp_py.indices())
    assert list(hub_probs_def_py.values()) == list(hub_probs_exp_py.values())
    assert hub_probs_32_py.nnz < hub_probs_def_py.nnz < hub_probs_unc_py.nnz
    assert list(hub_probs_def_py.indices()) != list(hub_probs_deg_py.indices()) or list(hub_probs_def_py.values()) != list(hub_probs_deg_py.values())

    fd1_py, fd2_py, fd3_py, fdef_py = eg.apply_relative_distance_floor([1e-7, 2.0], [2.0], [4.0])
    fd1_exp, fd2_exp, fd3_exp, fexp_py = eg.apply_relative_distance_floor(
        [1e-7, 2.0], [2.0], [4.0], eps_dist=1e-6, min_ratio=0.5
    )
    assert list(fd1_py) == list(fd1_exp) and list(fd2_py) == list(fd2_exp) and list(fd3_py) == list(fd3_exp)
    assert abs(fdef_py - fexp_py) < 1e-15 and abs(fdef_py - 0.500000025) < 1e-12
    fs1_py, fs2_py, fs3_py, fsm_py = eg.apply_relative_distance_floor([1e-8, 1e-6], [1e-6], [1e-6])
    assert abs(fsm_py - 1e-6) < 1e-15

    labels16 = [0] * 8 + [1] * 8
    mrep_py = eg.evaluate_metrics(
        g16,
        cmds_py,
        [eg.MetricTarget.LayoutDegeneracy, eg.MetricTarget.ClusterAreaFaithfulness],
        labels=labels16,
    )
    deg_det_py = mrep_py.layout_degeneracy_detail
    car_py = mrep_py.cluster_area_report
    assert deg_det_py is not None and car_py is not None
    assert car_py.cluster_ids is None and car_py.counts is None
    assert mrep_py["layout_degeneracy_detail"] == deg_det_py
    assert mrep_py["cluster_area_report"].caf == car_py.caf

    spec_payload = {
        "g16_edges": [int(v) for edge in g16_edges for v in edge],
        "n_hub": n_hub,
        "hub_edges": [int(v) for edge in edges_hub for v in edge],
        "aniso_coords": [float(v) for v in aniso_coords.ravel()],
        "diff_coords": [float(v) for v in diff_coords_py.ravel()],
        "diff_dim": int(diff_coords_py.shape[1]),
    }

    node_body = """
const g16 = mod.Graph.fromEdgeList(16, new Uint32Array(spec.g16_edges));
const cmds = mod.classicalMds2d(g16);
mod.normalizeLayout2d(cmds, 1.0, 42);
const cmdsCoords = Array.from(cmds.coordsView());
const rob = mod.classicalMds2d(g16);
mod.robustNormalizeLayout2d(rob, { targetStd: 1.5, quantile: 0.95, seed: 42 });
const robCoords = Array.from(rob.coordsView());
const perAxis = mod.Layout2d.fromCoords(new Float32Array(spec.aniso_coords));
mod.perAxisRobustNormalizeLayout2d(perAxis, { targetStd: 1.5, quantile: 0.75, seed: 42 });
const perAxisCoords = Array.from(perAxis.coordsView());
const rd = mod.rdMds(g16, { dims: 3, eigEps: 1e-10, tol: 1e-6, maxIterations: 1000, seed: 42 });
const rdCoords = Array.from(rd.copyCoords());
const resEmb = mod.computeResistanceEmbedding(g16, { dim: 3, tol: 1e-4, maxIterations: 300, seed: 42, eigEps: 1e-10 });
const diffEmb = mod.computeDiffusionEmbedding(g16, { dim: 3, t: 1.0, tol: 1e-4, maxIterations: 300, seed: 42 });
const repNd = mod.representativeMds(new Float64Array([0, 3, 1, 2, 2, 1, 3, 0]), 4, 2, 2);
const rerank = mod.buildRerankKnn(new Float64Array(spec.diff_coords), 16, spec.diff_dim, 4, { searchMode: mod.RerankSearchMode.kdtree(2, 2) });
const cappedKnn = mod.buildCapped12hopKnn(g16, 4, 42);
const rowProbs = mod.graphRowNormalizedProbabilities(g16);
const rowProbs12 = mod.graph12hopRowNormalizedProbabilities(g16, { w2: 0.5, max2hopPerNode: 4, degreeBeta: 0.35, seed: 42 });
const rowProbs12Rw = mod.graph12hopRowNormalizedProbabilitiesWithOptions(g16, { w2: 0.5, max2hopPerNode: 4, degreeBeta: 0.35, mode: mod.TwoHopSamplingMode.TwoStepRandomWalk, seed: 42 });
assert.deepEqual(Array.from(rowProbs12.indices()), Array.from(rowProbs12Rw.indices()));
assert.deepEqual(Array.from(rowProbs12.values()), Array.from(rowProbs12Rw.values()));
const sampledSnsStrat = mod.sampledScaleNormalizedStress(g16, cmds, { numPivots: 4, seed: 42 });
const symProbs = mod.symmetrizeRowNormalized(3, new Uint32Array([0, 1, 2, 3]), new Uint32Array([1, 2, 0]), new Float64Array([1, 1, 1]));
const prio = mod.buildGumap12hopPriorityCsr(3, {
  u1: new Uint32Array([0]),
  v1: new Uint32Array([1]),
  d1: new Float64Array([1]),
  u2: new Uint32Array([0, 1]),
  v2: new Uint32Array([2, 2]),
  d2: new Float64Array([2, 2]),
  tier2Margin: 1.1,
});
const d1 = new Float64Array([1e-6, 1.0]);
const d2 = new Float64Array([2.0]);
const d3 = new Float64Array([4.0]);
const floorVal = mod.applyRelativeDistanceFloor(d1, d2, d3, { epsDist: 1e-3, minRatio: 0.1 });

const gHub = mod.Graph.fromEdgeList(spec.n_hub, new Uint32Array(spec.hub_edges));
const hubProbsDef = mod.graph12hopRowNormalizedProbabilities(gHub);
const hubProbsExp = mod.graph12hopRowNormalizedProbabilitiesWithOptions(gHub, {
  w2: 0.5, max2hopPerNode: 256, degreeBeta: 0.0, mode: mod.TwoHopSamplingMode.TwoStepRandomWalk, seed: 42,
});
assert.deepEqual(Array.from(hubProbsDef.indptr()), Array.from(hubProbsExp.indptr()));
assert.deepEqual(Array.from(hubProbsDef.indices()), Array.from(hubProbsExp.indices()));
assert.deepEqual(Array.from(hubProbsDef.values()), Array.from(hubProbsExp.values()));

const fd1 = new Float64Array([1e-7, 2.0]);
const fd2 = new Float64Array([2.0]);
const fd3 = new Float64Array([4.0]);
const floorDefVal = mod.applyRelativeDistanceFloor(fd1, fd2, fd3);
const fd1Exp = new Float64Array([1e-7, 2.0]);
const fd2Exp = new Float64Array([2.0]);
const fd3Exp = new Float64Array([4.0]);
const floorDefExpVal = mod.applyRelativeDistanceFloor(fd1Exp, fd2Exp, fd3Exp, { epsDist: 1e-6, minRatio: 0.5 });
assert.equal(floorDefVal, floorDefExpVal);
assert.deepEqual(Array.from(fd1), Array.from(fd1Exp));
const fs1 = new Float64Array([1e-8, 1e-6]);
const fs2 = new Float64Array([1e-6]);
const fs3 = new Float64Array([1e-6]);
const floorSmVal = mod.applyRelativeDistanceFloor(fs1, fs2, fs3);
const labels16 = new Uint32Array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]);
const mrep = mod.evaluateMetrics(g16, cmds, [mod.MetricTarget.LayoutDegeneracy, mod.MetricTarget.ClusterAreaFaithfulness], { labels: labels16 });
const mrepRec = mrep.toRecord();
const degDetHandle = mrep.layoutDegeneracyDetail;
const carHandle = mrep.clusterAreaReport;
assert.ok(degDetHandle && carHandle);
assert.equal(carHandle.clusterIds(), undefined);
assert.equal(carHandle.counts(), undefined);
assert.equal(mrepRec.clusterAreaReport.uniqueLabels, undefined);

const out = {
  cmdsCoords, robCoords, perAxisCoords, rdCoords, sampledSnsStrat,
  res: { lams: Array.from(resEmb.lambdas()), coords: Array.from(resEmb.coords()) },
  diff: { tUsed: diffEmb.tUsed, lams: Array.from(diffEmb.lambdas()), coords: Array.from(diffEmb.coords()) },
  repCoords: Array.from(repNd.copyCoords()),
  rerank: { indptr: Array.from(rerank.indptr()), indices: Array.from(rerank.indices()), dists: Array.from(rerank.distances()) },
  cappedKnn: { k2Deg: Array.from(cappedKnn.k2Deg()), nTruncated2hop: cappedKnn.nTruncated2hop, indptr: Array.from(cappedKnn.knn().indptr()), indices: Array.from(cappedKnn.knn().indices()), dists: Array.from(cappedKnn.knn().distances()) },
  rowProbs: { indptr: Array.from(rowProbs.indptr()), indices: Array.from(rowProbs.indices()), values: Array.from(rowProbs.values()) },
  rowProbs12: { indptr: Array.from(rowProbs12.indptr()), indices: Array.from(rowProbs12.indices()), values: Array.from(rowProbs12.values()) },
  symProbs: { indptr: Array.from(symProbs.indptr()), indices: Array.from(symProbs.indices()), values: Array.from(symProbs.values()) },
  prio: { indptr: Array.from(prio.indptr()), indices: Array.from(prio.indices()), dists: Array.from(prio.distances()) },
  floor: { d1: Array.from(d1), d2: Array.from(d2), d3: Array.from(d3), val: floorVal },
  hubProbsDef: { indptr: Array.from(hubProbsDef.indptr()), indices: Array.from(hubProbsDef.indices()), values: Array.from(hubProbsDef.values()) },
  floorDef: { d1: Array.from(fd1), d2: Array.from(fd2), d3: Array.from(fd3), val: floorDefVal },
  floorSm: { d1: Array.from(fs1), d2: Array.from(fs2), d3: Array.from(fs3), val: floorSmVal },
  mrep: {
    degScalar: mrep.layoutDegeneracy,
    degDetail: degDetHandle.toRecord(),
    degRec: mrepRec.layoutDegeneracyDetail,
    cafScalar: mrep.clusterAreaFaithfulness,
    car: carHandle.toRecord(),
    carRec: mrepRec.clusterAreaReport,
  },
};

carHandle.free?.(); degDetHandle.free?.(); mrep.free?.(); hubProbsExp.free?.(); hubProbsDef.free?.(); gHub.free?.(); rowProbs12Rw.free?.();
prio.free?.(); symProbs.free?.(); rowProbs12.free?.(); rowProbs.free?.();
cappedKnn.free?.(); rerank.free?.(); repNd.free?.(); diffEmb.free?.(); resEmb.free?.();
rd.free?.(); perAxis.free?.(); rob.free?.(); cmds.free?.(); g16.free?.();

console.log(JSON.stringify(out));
"""
    ws = run_node_json(wasm_pkg, node_body, spec_payload)

    max_f32_diff = 0.0
    max_f64_diff = 0.0

    def check_close(label: str, a: Any, b: Any, tol: float, is_f32: bool = True) -> None:
        nonlocal max_f32_diff, max_f64_diff
        diff = check_array_close(label, a, b, tol)
        if is_f32:
            max_f32_diff = max(max_f32_diff, diff)
        else:
            max_f64_diff = max(max_f64_diff, diff)

    check_close("sampled_scale_normalized_stress/degree_stratified_k4", [sampled_sns_strat_py], [ws["sampledSnsStrat"]], 1e-6)
    check_close("classical_mds_2d", cmds_py.coords(copy=True), ws["cmdsCoords"], 1e-5)
    check_close("robust_normalize_layout_2d", rob_py.coords(copy=True), ws["robCoords"], 1e-5)
    check_close("per_axis_robust_normalize_layout_2d", per_axis_py.coords(copy=True), ws["perAxisCoords"], 1e-5)
    check_close("rd_mds", rd_py.coords(copy=True), ws["rdCoords"], 1e-4)
    check_close("compute_resistance_embedding/lambdas", res_lams_py, ws["res"]["lams"], 1e-10, is_f32=False)
    check_close("compute_resistance_embedding/coords", res_coords_py, ws["res"]["coords"], 1e-10, is_f32=False)
    check_close("compute_diffusion_embedding/t_used", [1.0], [ws["diff"]["tUsed"]], 1e-12, is_f32=False)
    check_close("compute_diffusion_embedding/lambdas", diff_lams_py, ws["diff"]["lams"], 1e-10, is_f32=False)
    check_close("compute_diffusion_embedding/coords", diff_coords_py, ws["diff"]["coords"], 1e-10, is_f32=False)
    check_close("representative_mds", rep_py.coords(copy=True), ws["repCoords"], 1e-5)

    rr_ptr = list(rerank_py.indptr())
    assert rr_ptr == ws["rerank"]["indptr"]
    for row_i in range(16):
        s, e = rr_ptr[row_i], rr_ptr[row_i + 1]
        py_pairs = sorted(zip(list(rerank_py.indices())[s:e], list(rerank_py.distances())[s:e]))
        ws_pairs = sorted(zip(ws["rerank"]["indices"][s:e], ws["rerank"]["dists"][s:e]))
        assert [c for c, _ in py_pairs] == [c for c, _ in ws_pairs], f"build_rerank_knn/row_{row_i} mismatch"
        check_close(f"build_rerank_knn/row_{row_i}_dists", [d for _, d in py_pairs], [d for _, d in ws_pairs], 1e-12, is_f32=False)

    assert list(row_probs_py.indptr()) == ws["rowProbs"]["indptr"]
    assert list(row_probs_py.indices()) == ws["rowProbs"]["indices"]
    check_close("graph_row_normalized_probabilities", row_probs_py.values(), ws["rowProbs"]["values"], 1e-12, is_f32=False)
    assert list(capped_k2_py) == ws["cappedKnn"]["k2Deg"]
    assert capped_res_py.stats["n_truncated_2hop"] == ws["cappedKnn"]["nTruncated2hop"]
    assert list(capped_knn_py.indptr()) == ws["cappedKnn"]["indptr"]
    assert list(capped_knn_py.indices()) == ws["cappedKnn"]["indices"]
    check_close("build_capped_12hop_knn", capped_knn_py.distances(), ws["cappedKnn"]["dists"], 1e-12, is_f32=False)
    assert list(row_probs12_py.indptr()) == ws["rowProbs12"]["indptr"]
    assert list(row_probs12_py.indices()) == ws["rowProbs12"]["indices"]
    check_close("graph_12hop_row_normalized_probabilities", row_probs12_py.values(), ws["rowProbs12"]["values"], 1e-12, is_f32=False)
    assert list(sym_probs_py.indptr()) == ws["symProbs"]["indptr"]
    assert list(sym_probs_py.indices()) == ws["symProbs"]["indices"]
    check_close("symmetrize_row_normalized", sym_probs_py.values(), ws["symProbs"]["values"], 1e-12, is_f32=False)
    assert list(prio_py.indptr()) == ws["prio"]["indptr"]
    assert list(prio_py.indices()) == ws["prio"]["indices"]
    check_close("build_gumap_12hop_priority_csr", prio_py.distances(), ws["prio"]["dists"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/d1", f1_py, ws["floor"]["d1"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/d2", f2_py, ws["floor"]["d2"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/d3", f3_py, ws["floor"]["d3"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/val", [floor_py], [ws["floor"]["val"]], 1e-12, is_f32=False)
    assert list(hub_probs_def_py.indptr()) == ws["hubProbsDef"]["indptr"]
    assert list(hub_probs_def_py.indices()) == ws["hubProbsDef"]["indices"]
    check_close("graph_12hop_row_normalized_probabilities/default_hub", hub_probs_def_py.values(), ws["hubProbsDef"]["values"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/def_d1", fd1_py, ws["floorDef"]["d1"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/def_d2", fd2_py, ws["floorDef"]["d2"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/def_d3", fd3_py, ws["floorDef"]["d3"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/def_val", [fdef_py], [ws["floorDef"]["val"]], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/sm_d1", fs1_py, ws["floorSm"]["d1"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/sm_d2", fs2_py, ws["floorSm"]["d2"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/sm_d3", fs3_py, ws["floorSm"]["d3"], 1e-12, is_f32=False)
    check_close("apply_relative_distance_floor/sm_val", [fsm_py], [ws["floorSm"]["val"]], 1e-12, is_f32=False)

    mr_ws = ws["mrep"]
    check_close("MetricReport.layout_degeneracy_detail/scalar", [mrep_py.layout_degeneracy], [mr_ws["degScalar"]], 1e-12, is_f32=False)
    for deg_src in (mr_ws["degDetail"], mr_ws["degRec"]):
        assert deg_det_py.num_nodes == deg_src["numNodes"]
        assert deg_det_py.num_edges == deg_src["numEdges"]
        assert deg_det_py.zero_length_edges == deg_src["zeroLengthEdges"]
        assert deg_det_py.is_bbox_degenerate == deg_src["isBboxDegenerate"]
        check_close(
            "MetricReport.layout_degeneracy_detail/ratios",
            [deg_det_py.excess_duplicate_ratio, deg_det_py.near_collision_ratio, deg_det_py.duplicate_ratio_f32],
            [deg_src["excessDuplicateRatio"], deg_src["nearCollisionRatio"], deg_src["duplicateRatioF32"]],
            1e-12,
            is_f32=False,
        )
    check_close("MetricReport.cluster_area_report/caf", [mrep_py.cluster_area_faithfulness], [mr_ws["cafScalar"]], 1e-12, is_f32=False)
    for car_src in (mr_ws["car"], mr_ws["carRec"]):
        assert car_py.g_eff == car_src["gEff"]
        assert car_py.num_clusters == car_src["numClusters"]
        assert car_py.num_nodes == car_src["numNodes"]
        check_close(
            "MetricReport.cluster_area_report/scalars",
            [car_py.caf, car_py.purity_adj, car_py.prop_vis, car_py.res_combined, car_py.spatial_coherence, car_py.effective_boundary_r95],
            [car_src["caf"], car_src["purityAdj"], car_src["propVis"], car_src["resCombined"], car_src["spatialCoherence"], car_src["effectiveBoundaryR95"]],
            1e-12,
            is_f32=False,
        )

    return [{
        "case": "cross_target_embeddings_knn_probs_py_vs_wasm",
        "status": "pass",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "max_f32_diff": round(max_f32_diff, 12),
        "max_f64_diff": round(max_f64_diff, 12),
    }]
