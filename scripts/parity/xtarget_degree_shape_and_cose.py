"""Cross-target Python <-> WASM parity for Hong 2022 dGG/dRNG, Fang 2025 dcGG/dcRNG, CoSE, and fCoSE."""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

from parity.common import (
    assert_non_panic_error,
    bind_call,
    check_array_close,
    make_asymmetric_coords,
    resolve_wasm_entries,
    run_node_json,
)


def _flatten_edges_py(edges: Any) -> list[int]:
    return [int(v) for row in edges for v in row]


def _check_fcose_constraints_held(coords: Any, tol: float = 1e-3) -> None:
    assert abs(float(coords[0, 0]) - (-80.0)) < tol, f"fixed x0={coords[0, 0]}"
    assert abs(float(coords[0, 1]) - 15.0) < tol, f"fixed y0={coords[0, 1]}"
    assert abs(float(coords[0, 1]) - float(coords[1, 1])) < tol, "h_align y0 != y1"
    assert abs(float(coords[2, 0]) - float(coords[3, 0])) < tol, "v_align x2 != x3"
    assert float(coords[2, 0]) - float(coords[1, 0]) >= 35.0 - tol, "rel_h x2 - x1 < 35"
    assert float(coords[3, 1]) - float(coords[0, 1]) >= 25.0 - tol, "rel_v y3 - y0 < 25"


def _run_py_degree_shape_checks(eg: Any, np: Any) -> dict[str, Any]:
    edges_star = [
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (2, 3), (3, 4), (4, 5), (5, 1),
        (5, 6), (6, 7), (7, 1),
    ]
    g_star = eg.Graph.from_edges(8, edges_star, directed=False, sanitize=True)
    c2 = np.array(
        [
            [0.0, 0.0], [1.0, 0.0], [0.3, 0.95], [-0.8, 0.58],
            [-0.8, -0.58], [0.3, -0.95], [1.5, -1.2], [1.8, 0.2],
        ],
        dtype=np.float32,
    )
    c3 = np.column_stack([c2, np.array([(i % 3) * 0.2 for i in range(8)], dtype=np.float32)])
    c4 = np.column_stack([c3, np.array([(i % 4) * 0.15 - 0.2 for i in range(8)], dtype=np.float32)])
    c_tor = np.array(
        [
            [0.05, 0.10], [0.22, 0.14], [0.92, 0.12], [0.48, 0.52],
            [0.64, 0.49], [0.73, 0.85], [0.15, 0.88], [0.85, 0.55],
        ],
        dtype=np.float32,
    )
    layouts = {
        "l2": eg.Layout2d.from_coords(c2),
        "l3": eg.Layout3d.from_coords(c3),
        "lnd": eg.LayoutNd.from_coords(c4),
        "mani": eg.ManifoldLayout2d.from_coords(eg.ManifoldKind.Torus2d, c_tor),
    }

    per_layout: dict[str, Any] = {}
    for lkey, lay in layouts.items():
        dgg_e = _flatten_edges_py(eg.degree_gabriel_graph_edges(g_star, lay))
        drng_e = _flatten_edges_py(eg.degree_relative_neighborhood_edges(g_star, lay))
        dcgg_e = _flatten_edges_py(eg.degree_constrained_gabriel_graph_edges(g_star, lay))
        dcrng_e = _flatten_edges_py(eg.degree_constrained_relative_neighborhood_edges(g_star, lay))
        dgg_s8 = float(eg.degree_gabriel_graph_preservation(g_star, lay, proximity_num_sectors=8))
        dgg_p = float(eg.degree_gabriel_graph_preservation(g_star, lay))
        drng_p = float(eg.degree_relative_neighborhood_preservation(g_star, lay))
        dcgg_p = float(eg.degree_constrained_gabriel_graph_preservation(g_star, lay))
        dcrng_p = float(eg.degree_constrained_relative_neighborhood_preservation(g_star, lay))
        assert abs(dgg_p - dgg_s8) < 1e-12
        assert set(zip(drng_e[0::2], drng_e[1::2])).issubset(set(zip(dgg_e[0::2], dgg_e[1::2])))
        assert set(zip(dcrng_e[0::2], dcrng_e[1::2])).issubset(set(zip(dcgg_e[0::2], dcgg_e[1::2])))
        for dc_flat in (dcgg_e, dcrng_e):
            deg_s = [0] * 8
            for v in dc_flat:
                deg_s[v] += 1
            for v in range(8):
                assert deg_s[v] <= g_star.degree(v)
        per_layout[lkey] = {
            "dgg_e": dgg_e, "drng_e": drng_e, "dcgg_e": dcgg_e, "dcrng_e": dcrng_e,
            "dgg_p": dgg_p, "drng_p": drng_p, "dcgg_p": dcgg_p, "dcrng_p": dcrng_p,
        }

    # Coincident duplicates in dGG (k_uv >= 1 allows witness)
    g_coinc = eg.Graph.from_edges(4, [(0, 2), (1, 2), (2, 3)], directed=False, sanitize=True)
    l_coinc = eg.Layout2d.from_coords(np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float32))
    coinc_dgg_e = _flatten_edges_py(eg.degree_gabriel_graph_edges(g_coinc, l_coinc))
    assert (0, 2) in set(zip(coinc_dgg_e[0::2], coinc_dgg_e[1::2]))
    assert (1, 2) in set(zip(coinc_dgg_e[0::2], coinc_dgg_e[1::2]))

    # Saturation + overflow-safe canonical ordering in dcGG/dcRNG
    g_sat = eg.Graph.from_edges(4, [(0, 1), (0, 2), (2, 3), (1, 3)], directed=False, sanitize=True)
    l_sat_f32 = eg.Layout2d.from_coords(np.array([[0.0, 0.0], [2.0e20, 0.0], [1.0e20, 0.0], [1.0e20, 1.0e19]], dtype=np.float32))
    sat_dcgg_e = _flatten_edges_py(eg.degree_constrained_gabriel_graph_edges(g_sat, l_sat_f32))
    sat_dcrng_e = _flatten_edges_py(eg.degree_constrained_relative_neighborhood_edges(g_sat, l_sat_f32))
    l_ovf_f64 = eg.Layout2d.from_coords(np.array([[0.0, 0.0], [1.0e160, 0.0], [2.0e160, 0.0], [1.0e160, 1.0]], dtype=np.float64))
    ovf_dcgg = set(map(tuple, eg.degree_constrained_gabriel_graph_edges(g_sat, l_ovf_f64).tolist()))
    ovf_dcrng = set(map(tuple, eg.degree_constrained_relative_neighborhood_edges(g_sat, l_ovf_f64).tolist()))
    assert (1, 3) in ovf_dcgg and (1, 3) in ovf_dcrng

    # evaluate_metrics & MetricReport + canonical Eades 2017 S_GG / S_RNG
    targets = [
        eg.MetricTarget.DegreeRelativeNeighborhoodPreservation,
        eg.MetricTarget.DegreeGabrielGraphPreservation,
        eg.MetricTarget.DegreeConstrainedRelativeNeighborhoodPreservation,
        eg.MetricTarget.DegreeConstrainedGabrielGraphPreservation,
    ]
    rep = eg.evaluate_metrics(g_star, layouts["l2"], targets, proximity_num_sectors=12)
    rep_dict = {k: float(v) for k, v in rep.to_dict().items()}
    assert abs(float(rep.degree_gabriel_graph_preservation) - per_layout["l2"]["dgg_p"]) < 1e-12
    eades_sgg = float(eg.gabriel_graph_preservation(g_star, layouts["l2"]))
    eades_srng = float(eg.relative_neighborhood_preservation(g_star, layouts["l2"]))

    # N=0, N=1, and fail-fast checks
    g0 = eg.Graph.from_edges(0, [])
    l0 = eg.Layout2d.zeros(0, dtype=eg.Dtype.Float32)
    g1 = eg.Graph.from_edges(1, [])
    l1 = eg.Layout2d.zeros(1, dtype=eg.Dtype.Float32)
    assert eg.degree_gabriel_graph_preservation(g0, l0) == 0.0
    assert eg.degree_constrained_relative_neighborhood_preservation(g1, l1) == 1.0
    l_nan = eg.Layout2d.from_coords(c2)
    l_nan.coords(copy=False)[0, 0] = float("nan")
    assert_non_panic_error("py/dgg/sectors0", bind_call(eg.degree_gabriel_graph_preservation, g_star, layouts["l2"], proximity_num_sectors=0))
    assert_non_panic_error("py/dgg/dim", bind_call(eg.degree_gabriel_graph_edges, g_star, eg.Layout2d.zeros(3, dtype=eg.Dtype.Float32)))
    assert_non_panic_error("py/dcrng/nan", bind_call(eg.degree_constrained_relative_neighborhood_preservation, g_star, l_nan))

    return {
        "edges_star": [int(v) for e in edges_star for v in e],
        "c2": c2.ravel().tolist(), "c3": c3.ravel().tolist(), "c4": c4.ravel().tolist(), "c_tor": c_tor.ravel().tolist(),
        "per_layout": per_layout, "coinc_dgg_e": coinc_dgg_e,
        "sat_dcgg_e": sat_dcgg_e, "sat_dcrng_e": sat_dcrng_e,
        "rep_dict": rep_dict, "eades_sgg": eades_sgg, "eades_srng": eades_srng,
    }


def _bounds_to_list(bounds: Any) -> list[list[float]]:
    return [[float(b.center_x), float(b.center_y), float(b.width), float(b.height), float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y)] for b in bounds]


def _run_py_compound_cose_fcose_checks(eg: Any, np: Any) -> dict[str, Any]:
    base_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    g_base = eg.Graph.from_edges(6, base_edges, directed=False, sanitize=True)
    aug_g, aug_parents = eg.augment_graph_with_cluster_parents(g_base, [10, 10, 10, 20, 20, 20])
    assert aug_g.num_nodes == 8 and aug_parents == [6, 6, 6, 7, 7, 7, None, None]

    # 3-level hierarchy (0,1)->6->8, (2,3)->7->8, 4->8, 5->root, 9->empty compound at root
    comp_edges = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (6, 7), (5, 9)]
    g_comp = eg.Graph.from_edges(10, comp_edges, directed=False, sanitize=True)
    parents: list[int | None] = [6, 6, 7, 7, 8, None, 8, 8, None, None]
    comp_flags = [False, False, False, False, False, False, True, True, True, True]
    widths = [20.0, 24.0, 22.0, 18.0, 26.0, 20.0, 30.0, 30.0, 30.0, 44.0]
    heights = [16.0, 18.0, 20.0, 14.0, 22.0, 16.0, 30.0, 30.0, 30.0, 34.0]

    assert eg.CoseConfig().seed == 42 and eg.FcoseConfig().seed == 42
    cose_results: dict[str, Any] = {}
    for bname, backend in (("grid", eg.CoseRepulsionBackend.Grid), ("exact", eg.CoseRepulsionBackend.Exact)):
        cfg = eg.CoseConfig(seed=17, max_iterations=18, padding=8.0, repulsion_backend=backend)
        sv_r = eg.CoseSolver(g_comp, parents=parents, compound_flags=comp_flags, widths=widths, heights=heights, config=cfg, dtype=eg.Dtype.Float32)
        sv_s = eg.CoseSolver(g_comp, parents=parents, compound_flags=comp_flags, widths=widths, heights=heights, config=cfg, dtype=eg.Dtype.Float32)
        lr = eg.Layout2d.zeros(10, dtype=eg.Dtype.Float32)
        ls = eg.Layout2d.zeros(10, dtype=eg.Dtype.Float32)
        sv_r.run(lr)
        while not sv_s.is_finished:
            sv_s.step(ls)
        assert np.array_equal(lr.coords(copy=True), ls.coords(copy=True))
        bnds = sv_r.compound_bounds()
        assert abs(float(bnds[9].width) - 44.0) < 1e-4 and abs(float(bnds[9].height) - 34.0) < 1e-4
        cose_results[bname] = {"coords": lr.coords(copy=True).ravel().tolist(), "bounds": _bounds_to_list(bnds)}

    l_cose_def = eg.Layout2d.zeros(10, dtype=eg.Dtype.Float32)
    l_cose_s42 = eg.Layout2d.zeros(10, dtype=eg.Dtype.Float32)
    eg.CoseSolver(g_comp, parents=parents, compound_flags=comp_flags, widths=widths, heights=heights, config=eg.CoseConfig(max_iterations=18), dtype=eg.Dtype.Float32).run(l_cose_def)
    eg.CoseSolver(g_comp, parents=parents, compound_flags=comp_flags, widths=widths, heights=heights, config=eg.CoseConfig(seed=42, max_iterations=18), dtype=eg.Dtype.Float32).run(l_cose_s42)
    assert np.array_equal(l_cose_def.coords(copy=True), l_cose_s42.coords(copy=True))
    cose_results["seed42_default"] = l_cose_def.coords(copy=True).ravel().tolist()

    g0, l0 = eg.Graph.from_edges(0, []), eg.Layout2d.zeros(0, dtype=eg.Dtype.Float32)
    g1, l1 = eg.Graph.from_edges(1, []), eg.Layout2d.zeros(1, dtype=eg.Dtype.Float32)
    assert eg.CoseSolver(g0, dtype=eg.Dtype.Float32).run(l0) == eg.SolverStatus.Converged
    assert eg.CoseSolver(g1, dtype=eg.Dtype.Float32).run(l1) == eg.SolverStatus.Converged

    # Fail-fast CoSE checks
    assert_non_panic_error("py/cose/cycle", bind_call(eg.CoseSolver, g_comp, parents=[1, 0] + [None] * 8))
    assert_non_panic_error("py/cose/oob", bind_call(eg.CoseSolver, g_comp, parents=[99] + [None] * 9))
    assert_non_panic_error("py/cose/anc_edge", bind_call(eg.CoseSolver, eg.Graph.from_edges(2, [(0, 1)]), parents=[1, None]))
    assert_non_panic_error("py/cose/max_iter0", bind_call(eg.CoseConfig, max_iterations=0))
    cose_tmp = eg.CoseSolver(g_comp, parents=parents, compound_flags=comp_flags, config=eg.CoseConfig(max_iterations=4), dtype=eg.Dtype.Float32)
    assert_non_panic_error("py/cose/run_steps0_dim", bind_call(cose_tmp.run_steps, eg.Layout2d.zeros(3, dtype=eg.Dtype.Float32), 0))

    # fCoSE Draft + Solver (Default, Proof, incremental use_spectral_init=False)
    constraints = eg.FcoseConstraints(
        fixed=[(0, -80.0, 15.0)],
        horizontal_alignments=[[0, 1]],
        vertical_alignments=[[2, 3]],
        relative_horizontal=[(1, 2, 35.0)],
        relative_vertical=[(0, 3, 25.0)],
    )
    inc_init = np.array(make_asymmetric_coords(10, scale=20.0), dtype=np.float32)

    cfg_def = eg.FcoseConfig(quality=eg.FcoseQuality.Default, seed=23, max_iterations=12, sampling_size=10, use_spectral_init=True, padding=8.0)
    gen_def = eg.FcoseDraftGenerator(g_comp, parents=parents, compound_flags=comp_flags, widths=widths, heights=heights, constraints=constraints, config=cfg_def, dtype=eg.Dtype.Float32)
    draft_lay = gen_def.generate()
    _check_fcose_constraints_held(draft_lay.coords(copy=True))

    fcose_results: dict[str, Any] = {
        "draft_coords": draft_lay.coords(copy=True).ravel().tolist(),
        "draft_bounds": _bounds_to_list(gen_def.compound_bounds()),
    }
    for ftag, qual, spec_init in (
        ("default_spec", eg.FcoseQuality.Default, True),
        ("proof_spec", eg.FcoseQuality.Proof, True),
        ("default_inc", eg.FcoseQuality.Default, False),
    ):
        cfg_f = eg.FcoseConfig(quality=qual, seed=23, max_iterations=12, sampling_size=10, use_spectral_init=spec_init, padding=8.0)
        sv_r = eg.FcoseSolver(g_comp, parents=parents, compound_flags=comp_flags, widths=widths, heights=heights, constraints=constraints, config=cfg_f, dtype=eg.Dtype.Float32)
        sv_s = eg.FcoseSolver(g_comp, parents=parents, compound_flags=comp_flags, widths=widths, heights=heights, constraints=constraints, config=cfg_f, dtype=eg.Dtype.Float32)
        base_arr = np.zeros((10, 2), dtype=np.float32) if spec_init else inc_init
        lr = eg.Layout2d.from_coords(base_arr)
        ls = eg.Layout2d.from_coords(base_arr)
        sv_r.run(lr)
        while not sv_s.is_finished:
            sv_s.step(ls)
            _check_fcose_constraints_held(ls.coords(copy=True))
        assert np.array_equal(lr.coords(copy=True), ls.coords(copy=True))
        fcose_results[ftag] = {"coords": lr.coords(copy=True).ravel().tolist(), "bounds": _bounds_to_list(sv_r.compound_bounds())}

    l_fcose_def = eg.Layout2d.zeros(10, dtype=eg.Dtype.Float32)
    l_fcose_s42 = eg.Layout2d.zeros(10, dtype=eg.Dtype.Float32)
    eg.FcoseSolver(g_comp, parents=parents, compound_flags=comp_flags, widths=widths, heights=heights, constraints=constraints, config=eg.FcoseConfig(max_iterations=12, sampling_size=10), dtype=eg.Dtype.Float32).run(l_fcose_def)
    eg.FcoseSolver(g_comp, parents=parents, compound_flags=comp_flags, widths=widths, heights=heights, constraints=constraints, config=eg.FcoseConfig(seed=42, max_iterations=12, sampling_size=10), dtype=eg.Dtype.Float32).run(l_fcose_s42)
    assert np.array_equal(l_fcose_def.coords(copy=True), l_fcose_s42.coords(copy=True))
    fcose_results["seed42_default"] = l_fcose_def.coords(copy=True).ravel().tolist()

    # Fail-fast fCoSE checks
    bad_cycle = eg.FcoseConstraints(relative_horizontal=[(0, 1, 10.0), (1, 0, 10.0)])
    bad_comp_c = eg.FcoseConstraints(fixed=[(8, 0.0, 0.0)])
    bad_inf = eg.FcoseConstraints(fixed=[(0, 0.0, 0.0), (1, 5.0, 0.0)], relative_horizontal=[(0, 1, 20.0)])
    assert_non_panic_error("py/fcose/cycle", bind_call(eg.FcoseSolver, g_comp, parents=parents, compound_flags=comp_flags, constraints=bad_cycle))
    assert_non_panic_error("py/fcose/compound_target", bind_call(eg.FcoseSolver, g_comp, parents=parents, compound_flags=comp_flags, constraints=bad_comp_c))
    assert_non_panic_error("py/fcose/infeasible", bind_call(eg.FcoseSolver, g_comp, parents=parents, compound_flags=comp_flags, constraints=bad_inf))
    assert_non_panic_error("py/fcose/max_iter0", bind_call(eg.FcoseConfig, max_iterations=0))

    return {
        "base_edges": [int(v) for e in base_edges for v in e],
        "aug_indptr": aug_g.indptr().tolist(), "aug_indices": aug_g.indices().tolist(), "aug_parents": aug_parents,
        "comp_edges": [int(v) for e in comp_edges for v in e],
        "parents": parents, "comp_flags": comp_flags, "widths": widths, "heights": heights,
        "inc_init": inc_init.ravel().tolist(),
        "cose": cose_results, "fcose": fcose_results,
    }


def _node_script_body() -> str:
    return """
const ds = spec.ds;
const gStar = mod.Graph.fromEdgeList(8, new Uint32Array(ds.edges_star));
const layouts = {
  l2: mod.Layout2d.fromCoords(new Float32Array(ds.c2)),
  l3: mod.Layout3d.fromCoords(new Float32Array(ds.c3)),
  lnd: mod.LayoutNd.fromCoords(8, 4, new Float32Array(ds.c4)),
  mani: mod.ManifoldLayout2d.fromCoords(mod.ManifoldKind.Torus2d, new Float32Array(ds.c_tor)),
};
const perLayout = {};
for (const [k, lay] of Object.entries(layouts)) {
  const dgg8 = mod.degreeGabrielGraphPreservation(gStar, lay, 8);
  const dggObj = mod.degreeGabrielGraphPreservation(gStar, lay, { proximityNumSectors: 8 });
  assert.ok(Math.abs(dgg8 - dggObj) < 1e-12);
  perLayout[k] = {
    dgg_e: Array.from(mod.degreeGabrielGraphEdges(gStar, lay)),
    drng_e: Array.from(mod.degreeRelativeNeighborhoodEdges(gStar, lay)),
    dcgg_e: Array.from(mod.degreeConstrainedGabrielGraphEdges(gStar, lay)),
    dcrng_e: Array.from(mod.degreeConstrainedRelativeNeighborhoodEdges(gStar, lay)),
    dgg_p: mod.degreeGabrielGraphPreservation(gStar, lay),
    drng_p: mod.degreeRelativeNeighborhoodPreservation(gStar, lay),
    dcgg_p: mod.degreeConstrainedGabrielGraphPreservation(gStar, lay),
    dcrng_p: mod.degreeConstrainedRelativeNeighborhoodPreservation(gStar, lay),
  };
}
const gCoinc = mod.Graph.fromEdgeList(4, new Uint32Array([0, 2, 1, 2, 2, 3]));
const lCoinc = mod.Layout2d.fromCoords(new Float32Array([0, 0, 0, 0, 1, 0, 2, 0]));
const coincDggE = Array.from(mod.degreeGabrielGraphEdges(gCoinc, lCoinc));
const gSat = mod.Graph.fromEdgeList(4, new Uint32Array([0, 1, 0, 2, 2, 3, 1, 3]));
const lSat = mod.Layout2d.fromCoords(new Float32Array([0, 0, 2e20, 0, 1e20, 0, 1e20, 1e19]));
const satDcggE = Array.from(mod.degreeConstrainedGabrielGraphEdges(gSat, lSat));
const satDcrngE = Array.from(mod.degreeConstrainedRelativeNeighborhoodEdges(gSat, lSat));
const rep = mod.evaluateMetrics(gStar, layouts.l2, [
  mod.MetricTarget.DegreeRelativeNeighborhoodPreservation,
  mod.MetricTarget.DegreeGabrielGraphPreservation,
  mod.MetricTarget.DegreeConstrainedRelativeNeighborhoodPreservation,
  mod.MetricTarget.DegreeConstrainedGabrielGraphPreservation,
], { proximityNumSectors: 12 });
const repRec = rep.toRecord();
assert.ok(Math.abs(rep.degreeGabrielGraphPreservation - perLayout.l2.dgg_p) < 1e-12);
const eadesSgg = mod.gabrielGraphPreservation(gStar, layouts.l2);
const eadesSrng = mod.relativeNeighborhoodPreservation(gStar, layouts.l2);
assertNonPanicError('wasm/dgg/sectors0', () => mod.degreeGabrielGraphPreservation(gStar, layouts.l2, 0));
assertNonPanicError('wasm/dgg/dim', () => mod.degreeGabrielGraphEdges(gStar, mod.Layout2d.zeros(3)));

const cc = spec.cc;
const gBase = mod.Graph.fromEdgeList(6, new Uint32Array(cc.base_edges));
const aug = mod.augmentGraphWithClusterParents(gBase, [10, 10, 10, 20, 20, 20]);
const gComp = mod.Graph.fromEdgeList(10, new Uint32Array(cc.comp_edges));
const baseOpts = { parents: cc.parents, compoundFlags: cc.comp_flags, widths: cc.widths, heights: cc.heights, padding: 8.0 };
const rectArr = (bnds) => bnds.map((b) => [b.centerX, b.centerY, b.width, b.height, b.minX, b.maxX, b.minY, b.maxY]);

const cose = {};
for (const [bname, bk] of [['grid', mod.CoseRepulsionBackend.Grid], ['exact', mod.CoseRepulsionBackend.Exact]]) {
  const opts = { ...baseOpts, seed: 17, maxIterations: 18, repulsionBackend: bk };
  const svR = new mod.CoseSolver(gComp, opts);
  const svS = new mod.CoseSolver(gComp, opts);
  const lr = mod.Layout2d.zeros(10);
  const ls = mod.Layout2d.zeros(10);
  svR.run(lr);
  while (!svS.isFinished) svS.step(ls);
  assert.deepEqual(Array.from(lr.coordsView()), Array.from(ls.coordsView()));
  cose[bname] = { coords: Array.from(lr.coordsView()), bounds: rectArr(svR.compoundBounds()) };
  lr.free(); ls.free(); svR.free(); svS.free();
}
{
  const defOpts = { parents: cc.parents, compoundFlags: cc.comp_flags, widths: cc.widths, heights: cc.heights, maxIterations: 18 };
  const lDef = mod.Layout2d.zeros(10);
  const lS42 = mod.Layout2d.zeros(10);
  const sDef = new mod.CoseSolver(gComp, defOpts);
  const sS42 = new mod.CoseSolver(gComp, { ...defOpts, seed: 42 });
  sDef.run(lDef); sS42.run(lS42);
  assert.deepEqual(Array.from(lDef.coordsView()), Array.from(lS42.coordsView()));
  cose.seed42_default = Array.from(lDef.coordsView());
  lDef.free(); lS42.free(); sDef.free(); sS42.free();
}
assert.equal(new mod.CoseSolver(mod.Graph.fromEdgeList(0, new Uint32Array([]))).run(mod.Layout2d.zeros(0)), mod.SolverStatus.Converged);
assert.equal(new mod.CoseSolver(mod.Graph.fromEdgeList(1, new Uint32Array([]))).run(mod.Layout2d.zeros(1)), mod.SolverStatus.Converged);
assertNonPanicError('wasm/cose/cycle', () => new mod.CoseSolver(gComp, { parents: [1, 0, -1, -1, -1, -1, -1, -1, -1, -1] }));
assertNonPanicError('wasm/cose/oob', () => new mod.CoseSolver(gComp, { parents: [99, -1, -1, -1, -1, -1, -1, -1, -1, -1] }));
assertNonPanicError('wasm/cose/anc', () => new mod.CoseSolver(mod.Graph.fromEdgeList(2, new Uint32Array([0, 1])), { parents: [1, -1] }));
assertNonPanicError('wasm/cose/max0', () => new mod.CoseSolver(gComp, { maxIterations: 0 }));
const cTmp = new mod.CoseSolver(gComp, { ...baseOpts, maxIterations: 4 });
assertNonPanicError('wasm/cose/rs0', () => cTmp.runSteps(mod.Layout2d.zeros(3), 0));
cTmp.free();

const constraints = {
  fixed: [[0, -80, 15]],
  horizontalAlignments: [[0, 1]],
  verticalAlignments: [[2, 3]],
  relativeHorizontal: [[1, 2, 35]],
  relativeVertical: [[0, 3, 25]],
};
const checkFcoseHeld = (v) => {
  assert.ok(Math.abs(v[0] - (-80)) < 1e-3 && Math.abs(v[1] - 15) < 1e-3);
  assert.ok(Math.abs(v[1] - v[3]) < 1e-3);
  assert.ok(Math.abs(v[4] - v[6]) < 1e-3);
  assert.ok(v[4] - v[2] >= 35 - 1e-3);
  assert.ok(v[7] - v[1] >= 25 - 1e-3);
};
const genDef = new mod.FcoseDraftGenerator(gComp, { ...baseOpts, constraints, quality: mod.FcoseQuality.Default, seed: 23, maxIterations: 12, samplingSize: 10, useSpectralInit: true });
const draftLay = genDef.generate();
checkFcoseHeld(draftLay.coordsView());
const fcose = { draft_coords: Array.from(draftLay.coordsView()), draft_bounds: rectArr(genDef.compoundBounds()) };
draftLay.free(); genDef.free();

const incInit = new Float32Array(cc.inc_init);
for (const [ftag, qual, specInit] of [
  ['default_spec', mod.FcoseQuality.Default, true],
  ['proof_spec', mod.FcoseQuality.Proof, true],
  ['default_inc', mod.FcoseQuality.Default, false],
]) {
  const opts = { ...baseOpts, constraints, quality: qual, seed: 23, maxIterations: 12, samplingSize: 10, useSpectralInit: specInit };
  const svR = new mod.FcoseSolver(gComp, opts);
  const svS = new mod.FcoseSolver(gComp, opts);
  const lr = specInit ? mod.Layout2d.zeros(10) : mod.Layout2d.fromCoords(incInit);
  const ls = specInit ? mod.Layout2d.zeros(10) : mod.Layout2d.fromCoords(incInit);
  svR.run(lr);
  while (!svS.isFinished) {
    svS.step(ls);
    checkFcoseHeld(ls.coordsView());
  }
  assert.deepEqual(Array.from(lr.coordsView()), Array.from(ls.coordsView()));
  fcose[ftag] = { coords: Array.from(lr.coordsView()), bounds: rectArr(svR.compoundBounds()) };
  lr.free(); ls.free(); svR.free(); svS.free();
}
{
  const defOpts = { parents: cc.parents, compoundFlags: cc.comp_flags, widths: cc.widths, heights: cc.heights, constraints, maxIterations: 12, samplingSize: 10 };
  const lDef = mod.Layout2d.zeros(10);
  const lS42 = mod.Layout2d.zeros(10);
  const sDef = new mod.FcoseSolver(gComp, defOpts);
  const sS42 = new mod.FcoseSolver(gComp, { ...defOpts, seed: 42 });
  sDef.run(lDef); sS42.run(lS42);
  assert.deepEqual(Array.from(lDef.coordsView()), Array.from(lS42.coordsView()));
  fcose.seed42_default = Array.from(lDef.coordsView());
  lDef.free(); lS42.free(); sDef.free(); sS42.free();
}
assertNonPanicError('wasm/fcose/cycle', () => new mod.FcoseSolver(gComp, { ...baseOpts, constraints: { relativeHorizontal: [[0, 1, 10], [1, 0, 10]] } }));
assertNonPanicError('wasm/fcose/comp', () => new mod.FcoseSolver(gComp, { ...baseOpts, constraints: { fixed: [[8, 0, 0]] } }));
assertNonPanicError('wasm/fcose/inf', () => new mod.FcoseSolver(gComp, { ...baseOpts, constraints: { fixed: [[0, 0, 0], [1, 5, 0]], relativeHorizontal: [[0, 1, 20]] } }));
assertNonPanicError('wasm/fcose/max0', () => new mod.FcoseSolver(gComp, { maxIterations: 0 }));

const out = {
  perLayout, coincDggE, satDcggE, satDcrngE, repRec, eadesSgg, eadesSrng,
  augIndptr: Array.from(aug.graph.indptr()), augIndices: Array.from(aug.graph.indices()), augParents: Array.from(aug.parents),
  cose, fcose,
};
gComp.free(); aug.graph.free(); gBase.free(); gSat.free(); lSat.free(); gCoinc.free(); lCoinc.free();
rep.free(); gStar.free();
Object.values(layouts).forEach((l) => l.free());
console.log(JSON.stringify(out));
"""


def run_cross_target_degree_shape_and_cose_parity(
    eg: Any, wasm_pkg: pathlib.Path
) -> list[dict[str, Any]]:
    """Verify Python float32 <-> WASM f32 parity for degree-shape metrics, CoSE, and fCoSE."""
    import numpy as np

    if not hasattr(eg, "degree_gabriel_graph_preservation") or not hasattr(eg, "CoseSolver"):
        return []
    if resolve_wasm_entries(wasm_pkg) is None:
        return []

    t0 = time.perf_counter()
    ds = _run_py_degree_shape_checks(eg, np)
    cc = _run_py_compound_cose_fcose_checks(eg, np)
    ws = run_node_json(wasm_pkg, _node_script_body(), {"ds": ds, "cc": cc})

    max_f32_diff = 0.0
    max_f64_diff = 0.0

    for lkey, py_l in ds["per_layout"].items():
        ws_l = ws["perLayout"][lkey]
        for ek in ("dgg_e", "drng_e", "dcgg_e", "dcrng_e"):
            assert py_l[ek] == ws_l[ek], f"edge mismatch {lkey}/{ek}"
        for pk in ("dgg_p", "drng_p", "dcgg_p", "dcrng_p"):
            max_f64_diff = max(max_f64_diff, check_array_close(f"{lkey}/{pk}", [py_l[pk]], [ws_l[pk]], 1e-12))

    assert ds["coinc_dgg_e"] == ws["coincDggE"]
    assert ds["sat_dcgg_e"] == ws["satDcggE"]
    assert ds["sat_dcrng_e"] == ws["satDcrngE"]

    key_map = {
        "degree_relative_neighborhood_preservation": "degreeRelativeNeighborhoodPreservation",
        "degree_gabriel_graph_preservation": "degreeGabrielGraphPreservation",
        "degree_constrained_relative_neighborhood_preservation": "degreeConstrainedRelativeNeighborhoodPreservation",
        "degree_constrained_gabriel_graph_preservation": "degreeConstrainedGabrielGraphPreservation",
    }
    for pk, wk in key_map.items():
        max_f64_diff = max(max_f64_diff, check_array_close(f"report/{pk}", [ds["rep_dict"][pk]], [ws["repRec"][wk]], 1e-12))
    max_f64_diff = max(max_f64_diff, check_array_close("eades/sgg", [ds["eades_sgg"]], [ws["eadesSgg"]], 1e-12))
    max_f64_diff = max(max_f64_diff, check_array_close("eades/srng", [ds["eades_srng"]], [ws["eadesSrng"]], 1e-12))

    assert cc["aug_indptr"] == ws["augIndptr"]
    assert cc["aug_indices"] == ws["augIndices"]
    assert [-1 if p is None else p for p in cc["aug_parents"]] == ws["augParents"]

    for bname in ("grid", "exact"):
        max_f32_diff = max(max_f32_diff, check_array_close(f"cose/{bname}/coords", cc["cose"][bname]["coords"], ws["cose"][bname]["coords"], 1e-4))
        max_f32_diff = max(max_f32_diff, check_array_close(f"cose/{bname}/bounds", cc["cose"][bname]["bounds"], ws["cose"][bname]["bounds"], 1e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("cose/seed42_default", cc["cose"]["seed42_default"], ws["cose"]["seed42_default"], 1e-4))

    max_f32_diff = max(max_f32_diff, check_array_close("fcose/draft/coords", cc["fcose"]["draft_coords"], ws["fcose"]["draft_coords"], 5e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("fcose/draft/bounds", cc["fcose"]["draft_bounds"], ws["fcose"]["draft_bounds"], 5e-4))
    for ftag in ("default_spec", "proof_spec", "default_inc"):
        max_f32_diff = max(max_f32_diff, check_array_close(f"fcose/{ftag}/coords", cc["fcose"][ftag]["coords"], ws["fcose"][ftag]["coords"], 5e-4))
        max_f32_diff = max(max_f32_diff, check_array_close(f"fcose/{ftag}/bounds", cc["fcose"][ftag]["bounds"], ws["fcose"][ftag]["bounds"], 5e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("fcose/seed42_default", cc["fcose"]["seed42_default"], ws["fcose"]["seed42_default"], 5e-4))

    assert math.isfinite(max_f32_diff) and math.isfinite(max_f64_diff)
    return [{
        "case": "cross_target_degree_shape_and_cose_py_vs_wasm",
        "status": "pass",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "max_f32_diff": round(max_f32_diff, 12),
        "max_f64_diff": round(max_f64_diff, 12),
    }]
