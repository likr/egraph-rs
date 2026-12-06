"""Cross-target Python <-> WASM parity for Wave 3-4 migrated solver options and fail-fast validation."""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

from parity.common import (
    bind_call,
    check_array_close,
    make_barbell_edges,
    make_grid_edges,
    resolve_wasm_entries,
    run_node_json,
)


def _assert_py_err(label: str, exc_cls: type[BaseException], fn: Any) -> None:
    try:
        fn()
    except exc_cls:
        return
    raise AssertionError(f"{label}: expected {exc_cls.__name__} but succeeded")


def _run_py_checks(eg: Any) -> dict[str, Any]:
    import numpy as np

    g16_edges = make_grid_edges(4, 4)
    g16 = eg.Graph.from_edges(16, g16_edges, directed=False, sanitize=True)
    g_bb = eg.Graph.from_edges(12, make_barbell_edges(6), directed=False, sanitize=True)
    labels16 = [i // 4 for i in range(16)]
    hw = np.full(16, 0.35, dtype=np.float32)
    hh = np.full(16, 0.25, dtype=np.float32)

    def run_l2(solver: Any, n: int = 16) -> Any:
        lay = eg.Layout2d.init(n, seed=17, dtype=eg.Dtype.Float32)
        solver.run(lay)
        return lay.coords(copy=True).ravel()

    out: dict[str, Any] = {
        "g16_edges": [int(v) for e in g16_edges for v in e],
        "g_bb_edges": [int(v) for e in make_barbell_edges(6) for v in e],
        "labels16": labels16,
        "hw": hw.tolist(),
        "hh": hh.tolist(),
        "fa2": run_l2(eg.ForceAtlas2Solver(
            g16, iterations=6, prevent_overlap=True, default_max_displacement_base=25.0,
            coulomb_eps_sq=1e-5, min_speed=1e-3, overlap_dprime_min=1e-5,
            overlap_repulsion_k=50.0, overlap_quadtree_max_depth=16,
            overlap_quadtree_coincident_sq=1e-10, seed=42, dtype=eg.Dtype.Float32,
        )),
        "linlog": run_l2(eg.LinLogSolver(
            g16, iterations=6, isolated_node_mass=0.05, default_max_displacement_base=25.0,
            coulomb_eps_sq=1e-5, min_speed=1e-3, max_speed=5.0, quadtree_max_depth=16,
            quadtree_coincident_dist_sq=1e-10, seed=42, dtype=eg.Dtype.Float32,
        )),
        "fr": run_l2(eg.FruchtermanReingoldSolver(
            g16, backend=eg.FrBackend.BarnesHut, iterations=6, gravity=0.5,
            coincident_dist_sq=1e-20, coincident_perturb_dist=1e-5,
            bh_eps_sq=1e-10, gravity_anchor_limit=8, seed=42, dtype=eg.Dtype.Float32,
        )),
        "yh": run_l2(eg.YifanHuSolver(
            g_bb, max_iterations_per_level=6, min_coarsen_size=6,
            max_coarsen_levels=16, prolongation_jitter_factor=0.02, seed=42, dtype=eg.Dtype.Float32,
        ), n=12),
        "gem": run_l2(eg.GemSolver(
            g16, max_iterations=8, min_dist_sq=1e-10, min_norm=1e-14, seed=42, dtype=eg.Dtype.Float32,
        )),
        "maxent": run_l2(eg.MaxentStressSolver(
            g16, stages=2, steps_per_stage=5, collapsed_span_eps=1e-10,
            min_norm_sq_sum=1e-10, seed=42, dtype=eg.Dtype.Float32,
        )),
        "kk": run_l2(eg.KamadaKawaiSolver(
            g16, max_iterations=15, hessian_det_tol=1e-10, min_separation=1e-10,
            max_newton_step=1e4, dtype=eg.Dtype.Float32,
        )),
        "sm": run_l2(eg.StressMajorizationSolver.from_graph(
            g16, max_iterations=8, backtrack_alphas=[0.5, 0.25], dtype=eg.Dtype.Float32,
        )),
        "prism": run_l2(eg.PrismOverlapRemoval(
            hw, hh, max_iterations=10, min_edge_dist=1e-7, min_weight_dist=1e-5,
            inner_majorization_iters=2, overlap_weight_boost=8.0, ssor_omega=1.1,
            overlap_micro_dist_ratio=1e-3, stall_no_improve_streak=4, seed=42, dtype=eg.Dtype.Float32,
        )),
        "forbid": run_l2(eg.ForbidOverlapRemoval(
            hw, hh, max_scale_iters=4, sgd_iterations=6, min_edge_dist=1e-7,
            min_target_dist=1e-5, sgd2_eps=0.02, seed=42, dtype=eg.Dtype.Float32,
        )),
        "gtree": run_l2(eg.GTreeOverlapRemoval(
            hw, hh, max_iterations=6, min_edge_dist=1e-7, max_stage2_final_iters=16,
            seed=42, dtype=eg.Dtype.Float32,
        )),
        "refine": run_l2(eg.SpatialIntruderRefiner(
            g16, iterations=2, max_weight_ratio=100.0,
            two_hop_strategy=eg.TwoHopRefinerStrategy.exact_non_hub_csr(32),
            seed=42, dtype=eg.Dtype.Float32,
        )),
        "cl_ref": run_l2(eg.ClusterRefineSolver(
            labels16, max_iterations=4, geom_eps=1e-9, seed=42, dtype=eg.Dtype.Float32,
        )),
        "sfc": eg.SfcLayout(
            g16, resolution_order=4, max_order=8, seed=42, dtype=eg.Dtype.Float32
        ).generate().coords(copy=True).ravel(),
        "grip": run_l2(eg.GripSolver(
            g16, rounds_min=2, rounds_max=4, min_separation_sq_factor=1e-10,
            coincident_sq_factor=1e-14, treemap_padding=0.12, seed=42, dtype=eg.Dtype.Float32,
        )),
        "backbone": run_l2(eg.BackboneSolver(
            g16, iterations=6, weight_tie_eps=1e-9, seed=42, dtype=eg.Dtype.Float32,
        )),
        "sel_fr": run_l2(eg.SelLayoutSolver(
            g16, layout_backend=eg.SelLayoutBackend.Fr, iterations=6,
            unassigned_entropy_sentinel=50.0,
            fr_config={"backend": eg.FrBackend.BarnesHut, "bh_eps_sq": 1e-10, "gravity_anchor_limit": 8},
            seed=42, dtype=eg.Dtype.Float32,
        )),
        "sel_tfdp": run_l2(eg.SelLayoutSolver(
            g16, layout_backend=eg.SelLayoutBackend.TFdp, iterations=6,
            t_fdp_config={"quadtree_max_depth": 16, "coincident_dist_sq": 1e-10},
            seed=42, dtype=eg.Dtype.Float32,
        )),
        "gib": run_l2(eg.GroupInABoxSolver(
            g16, labels16, intra_iterations=6, fd_iterations=6, geom_eps=1e-9, seed=42, dtype=eg.Dtype.Float32,
        )),
    }

    p1d_arr = np.array([2.0, 0.0, 1.0, 3.0], dtype=np.float32)
    sc = [eg.SeparationConstraint(0, 1, 1.5), eg.SeparationConstraint(1, 2, 1.0)]
    eg.project_1d(p1d_arr, sc, violation_tol=1e-5, split_lm_tol=1e-6)
    out["proj1d"] = p1d_arr

    l_axis = eg.Layout2d.from_coords(np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 2.0]], dtype=np.float32))
    eg.project_layout_axis(l_axis, eg.LayoutAxis.X, sc, violation_tol=1e-5, split_lm_tol=1e-6)
    out["proj_axis"] = l_axis.coords(copy=True).ravel()

    l_td = eg.Layout2d.from_coords(np.array([[0.0, 0.0], [1e-7, 1e-7], [2.0, 0.0], [2.0, 2.0]], dtype=np.float32))
    td = eg.TwinDeclutterer(degenerate_diag_eps=1e-10, dtype=eg.Dtype.Float32)
    assert math.isclose(td.degenerate_diag_eps, 1e-10, rel_tol=1e-6)
    td.apply(l_td)
    out["td"] = l_td.coords(copy=True).ravel()

    l_fdeb = eg.Layout2d.init(16, seed=17, dtype=eg.Dtype.Float32)
    poly = eg.EdgePolylines.straight_line_from_graph(g16, l_fdeb)
    eg.FdebSolver(
        poly, cycles=2, steps_per_cycle=4, minimum_edge_compatibility=0.0,
        min_edge_len=1e-9, min_seg_dist=1e-9, max_spring_alpha_kp=0.35,
    ).run(poly)
    out["fdeb"] = poly.points(copy=True).ravel()

    bad_cases: list[tuple[str, type[BaseException], Any]] = [
        ("fa2/qt0", eg.InvalidInputError, bind_call(eg.ForceAtlas2Solver, g16, overlap_quadtree_max_depth=0)),
        ("fa2/disp0", eg.InvalidInputError, bind_call(eg.ForceAtlas2Solver, g16, default_max_displacement_base=0.0)),
        ("linlog/mass_neg", eg.InvalidInputError, bind_call(eg.LinLogSolver, g16, isolated_node_mass=-1.0)),
        ("linlog/qt0", eg.InvalidInputError, bind_call(eg.LinLogSolver, g16, quadtree_max_depth=0)),
        ("fr/anchor0", eg.InvalidInputError, bind_call(eg.FruchtermanReingoldSolver, g16, gravity_anchor_limit=0)),
        ("fr/perturb0", eg.InvalidInputError, bind_call(eg.FruchtermanReingoldSolver, g16, coincident_perturb_dist=0.0)),
        ("yh/levels0", eg.InvalidInputError, bind_call(eg.YifanHuSolver, g16, max_coarsen_levels=0)),
        ("yh/jitter_neg", eg.InvalidInputError, bind_call(eg.YifanHuSolver, g16, prolongation_jitter_factor=-0.1)),
        ("gem/dist_neg", eg.InvalidInputError, bind_call(eg.GemSolver, g16, min_dist_sq=-1.0)),
        ("maxent/span_neg", eg.InvalidInputError, bind_call(eg.MaxentStressSolver, g16, collapsed_span_eps=-1.0)),
        ("kk/newton0", eg.InvalidInputError, bind_call(eg.KamadaKawaiSolver, g16, max_newton_step=0.0)),
        ("sm/alphas_empty", eg.InvalidInputError, bind_call(eg.StressMajorizationSolver.from_graph, g16, backtrack_alphas=[])),
        ("sm/alphas_neg", eg.InvalidInputError, bind_call(eg.StressMajorizationSolver.from_graph, g16, backtrack_alphas=[0.5, -0.1])),
        ("sm/alphas_nan", eg.NonFiniteValueError, bind_call(eg.StressMajorizationSolver.from_graph, g16, backtrack_alphas=[float("nan")])),
        ("proj1d/tol_neg", eg.InvalidInputError, bind_call(eg.project_1d, p1d_arr, sc, violation_tol=-1.0)),
        ("td/eps_neg", eg.InvalidInputError, bind_call(eg.TwinDeclutterer, degenerate_diag_eps=-1.0)),
        ("prism/omega0", eg.InvalidInputError, bind_call(eg.PrismOverlapRemoval, hw, hh, ssor_omega=0.0)),
        ("prism/maj0", eg.InvalidInputError, bind_call(eg.PrismOverlapRemoval, hw, hh, inner_majorization_iters=0)),
        ("forbid/eps0", eg.InvalidInputError, bind_call(eg.ForbidOverlapRemoval, hw, hh, sgd2_eps=0.0)),
        ("gtree/edge_neg", eg.InvalidInputError, bind_call(eg.GTreeOverlapRemoval, hw, hh, min_edge_dist=-1.0)),
        ("refine/wratio0", eg.InvalidInputError, bind_call(eg.SpatialIntruderRefiner, g16, max_weight_ratio=0.0)),
        ("cl_ref/eps_neg", eg.InvalidInputError, bind_call(eg.ClusterRefineSolver, labels16, geom_eps=-1.0)),
        ("sfc/order_gt_max", eg.InvalidInputError, bind_call(eg.SfcLayout, g16, resolution_order=9, max_order=8)),
        ("sfc/max_order16", eg.InvalidInputError, bind_call(eg.SfcLayout, g16, max_order=16)),
        ("grip/pad_neg", eg.InvalidInputError, bind_call(eg.GripSolver, g16, treemap_padding=-0.1)),
        ("backbone/tie_neg", eg.InvalidInputError, bind_call(eg.BackboneSolver, g16, weight_tie_eps=-1.0)),
        ("sel/sent_nan", eg.NonFiniteValueError, bind_call(eg.SelLayoutSolver, g16, unassigned_entropy_sentinel=float("nan"))),
        ("gib/eps_neg", eg.InvalidInputError, bind_call(eg.GroupInABoxSolver, g16, labels16, geom_eps=-1.0)),
        ("fdeb/kp0", eg.InvalidInputError, bind_call(eg.FdebSolver, poly, max_spring_alpha_kp=0.0)),
        ("fdeb/edge_len0", eg.InvalidInputError, bind_call(eg.FdebSolver, poly, min_edge_len=0.0)),
    ]
    for lbl, exc_cls, fn in bad_cases:
        _assert_py_err(f"py/{lbl}", exc_cls, fn)

    return out


_NODE_SCRIPT = """
const expectCode = (label, expectedCode, fn) => {
  let caught = false;
  try { fn(); } catch (err) {
    assert.ok(!(err instanceof WebAssembly.RuntimeError), `${label} RuntimeError: ${err}`);
    assert.equal(err.code, expectedCode, `${label}: expected ${expectedCode}, got ${err.code}`);
    caught = true;
  }
  assert.ok(caught, `${label}: expected ${expectedCode} but succeeded`);
};

const g16 = mod.Graph.fromEdgeList(16, new Uint32Array(spec.g16_edges));
const gBb = mod.Graph.fromEdgeList(12, new Uint32Array(spec.g_bb_edges));
const labels16 = new Uint32Array(spec.labels16);
const hw = new Float32Array(spec.hw);
const hh = new Float32Array(spec.hh);

const runL2 = (makeSolver, n = 16) => {
  const lay = mod.Layout2d.init(n, { seed: 17 });
  const sv = makeSolver();
  sv.run(lay);
  const res = Array.from(lay.coordsView());
  sv.free?.(); lay.free?.();
  return res;
};

const sc = [{ left: 0, right: 1, gap: 1.5 }, { left: 1, right: 2, gap: 1.0 }];
const p1dArr = new Float32Array([2.0, 0.0, 1.0, 3.0]);
mod.project1d(p1dArr, sc, { violationTol: 1e-5, splitLmTol: 1e-6 });

const lAxis = mod.Layout2d.fromCoords(new Float32Array([2.0, 0.0, 0.0, 1.0, 1.0, 2.0]));
mod.projectLayoutAxis(lAxis, mod.LayoutAxis.X, sc, { violationTol: 1e-5, splitLmTol: 1e-6 });
const projAxis = Array.from(lAxis.coordsView());

const lTd = mod.Layout2d.fromCoords(new Float32Array([0, 0, 1e-7, 1e-7, 2, 0, 2, 2]));
const td = new mod.TwinDeclutterer({ degenerateDiagEps: 1e-10 });
td.apply(lTd);
const tdCoords = Array.from(lTd.coordsView());

const lFdeb = mod.Layout2d.init(16, { seed: 17 });
const poly = mod.EdgePolylines.straightLineFromGraph(g16, lFdeb);
const svFdeb = new mod.FdebSolver(poly, {
  cycles: 2, stepsPerCycle: 4, minimumEdgeCompatibility: 0.0,
  minEdgeLen: 1e-9, minSegDist: 1e-9, maxSpringAlphaKp: 0.35,
});
svFdeb.run(poly);
const fdebCoords = Array.from(poly.pointsView());

const sfcGen = new mod.SfcLayout(g16, { resolutionOrder: 4, maxOrder: 8, seed: 42 });
const lSfc = sfcGen.generate();
const sfcCoords = Array.from(lSfc.coordsView());

const out = {
  fa2: runL2(() => new mod.ForceAtlas2Solver(g16, {
    iterations: 6, preventOverlap: true, defaultMaxDisplacementBase: 25.0,
    coulombEpsSq: 1e-5, minSpeed: 1e-3, overlapDprimeMin: 1e-5,
    overlapRepulsionK: 50.0, overlapQuadtreeMaxDepth: 16,
    overlapQuadtreeCoincidentSq: 1e-10, seed: 42,
  })),
  linlog: runL2(() => new mod.LinLogSolver(g16, {
    iterations: 6, isolatedNodeMass: 0.05, defaultMaxDisplacementBase: 25.0,
    coulombEpsSq: 1e-5, minSpeed: 1e-3, maxSpeed: 5.0, quadtreeMaxDepth: 16,
    quadtreeCoincidentDistSq: 1e-10, seed: 42,
  })),
  fr: runL2(() => new mod.FruchtermanReingoldSolver(g16, {
    backend: mod.FrBackend.BarnesHut, iterations: 6, gravity: 0.5,
    coincidentDistSq: 1e-20, coincidentPerturbDist: 1e-5,
    bhEpsSq: 1e-10, gravityAnchorLimit: 8, seed: 42,
  })),
  yh: runL2(() => new mod.YifanHuSolver(gBb, {
    maxIterationsPerLevel: 6, minCoarsenSize: 6, maxCoarsenLevels: 16,
    prolongationJitterFactor: 0.02, seed: 42,
  }), 12),
  gem: runL2(() => new mod.GemSolver(g16, { maxIterations: 8, minDistSq: 1e-10, minNorm: 1e-14, seed: 42 })),
  maxent: runL2(() => new mod.MaxentStressSolver(g16, {
    stages: 2, stepsPerStage: 5, collapsedSpanEps: 1e-10, minNormSqSum: 1e-10, seed: 42,
  })),
  kk: runL2(() => new mod.KamadaKawaiSolver(g16, {
    maxIterations: 15, hessianDetTol: 1e-10, minSeparation: 1e-10, maxNewtonStep: 1e4,
  })),
  sm: runL2(() => mod.StressMajorizationSolver.fromGraph(g16, { maxIterations: 8, backtrackAlphas: [0.5, 0.25] })),
  prism: runL2(() => new mod.PrismOverlapRemoval(hw, hh, {
    maxIterations: 10, minEdgeDist: 1e-7, minWeightDist: 1e-5, innerMajorizationIters: 2,
    overlapWeightBoost: 8.0, ssorOmega: 1.1, overlapMicroDistRatio: 1e-3,
    stallNoImproveStreak: 4, seed: 42,
  })),
  forbid: runL2(() => new mod.ForbidOverlapRemoval(hw, hh, {
    maxScaleIters: 4, sgdIterations: 6, minEdgeDist: 1e-7, minTargetDist: 1e-5, sgd2Eps: 0.02, seed: 42,
  })),
  gtree: runL2(() => new mod.GTreeOverlapRemoval(hw, hh, {
    maxIterations: 6, minEdgeDist: 1e-7, maxStage2FinalIters: 16, seed: 42,
  })),
  refine: runL2(() => new mod.SpatialIntruderRefiner(g16, {
    iterations: 2, maxWeightRatio: 100.0,
    twoHopStrategy: mod.TwoHopRefinerStrategy.exactNonHubCsr(32), seed: 42,
  })),
  cl_ref: runL2(() => new mod.ClusterRefineSolver(labels16, { maxIterations: 4, geomEps: 1e-9, seed: 42 })),
  sfc: sfcCoords,
  grip: runL2(() => new mod.GripSolver(g16, {
    roundsMin: 2, roundsMax: 4, minSeparationSqFactor: 1e-10, coincidentSqFactor: 1e-14,
    treemapPadding: 0.12, seed: 42,
  })),
  backbone: runL2(() => new mod.BackboneSolver(g16, { iterations: 6, weightTieEps: 1e-9, seed: 42 })),
  sel_fr: runL2(() => new mod.SelLayoutSolver(g16, {
    layoutBackend: mod.SelLayoutBackend.Fr, iterations: 6, unassignedEntropySentinel: 50.0,
    frConfig: { backend: mod.FrBackend.BarnesHut, bhEpsSq: 1e-10, gravityAnchorLimit: 8 }, seed: 42,
  })),
  sel_tfdp: runL2(() => new mod.SelLayoutSolver(g16, {
    layoutBackend: mod.SelLayoutBackend.TFdp, iterations: 6,
    tFdpConfig: { quadtreeMaxDepth: 16, coincidentDistSq: 1e-10 }, seed: 42,
  })),
  gib: runL2(() => new mod.GroupInABoxSolver(g16, labels16, {
    intraIterations: 6, fdIterations: 6, geomEps: 1e-9, seed: 42,
  })),
  proj1d: Array.from(p1dArr),
  proj_axis: projAxis,
  td: tdCoords,
  fdeb: fdebCoords,
};

const badCases = [
  ['fa2/qt0', 'InvalidInput', () => new mod.ForceAtlas2Solver(g16, { overlapQuadtreeMaxDepth: 0 })],
  ['fa2/disp0', 'InvalidInput', () => new mod.ForceAtlas2Solver(g16, { defaultMaxDisplacementBase: 0 })],
  ['linlog/mass', 'InvalidInput', () => new mod.LinLogSolver(g16, { isolatedNodeMass: -1 })],
  ['linlog/qt0', 'InvalidInput', () => new mod.LinLogSolver(g16, { quadtreeMaxDepth: 0 })],
  ['fr/anchor0', 'InvalidInput', () => new mod.FruchtermanReingoldSolver(g16, { gravityAnchorLimit: 0 })],
  ['fr/perturb0', 'InvalidInput', () => new mod.FruchtermanReingoldSolver(g16, { coincidentPerturbDist: 0 })],
  ['yh/levels0', 'InvalidInput', () => new mod.YifanHuSolver(g16, { maxCoarsenLevels: 0 })],
  ['yh/jitter', 'InvalidInput', () => new mod.YifanHuSolver(g16, { prolongationJitterFactor: -0.1 })],
  ['gem/dist_neg', 'InvalidInput', () => new mod.GemSolver(g16, { minDistSq: -1 })],
  ['maxent/span_neg', 'InvalidInput', () => new mod.MaxentStressSolver(g16, { collapsedSpanEps: -1 })],
  ['kk/newton0', 'InvalidInput', () => new mod.KamadaKawaiSolver(g16, { maxNewtonStep: 0 })],
  ['sm/empty', 'InvalidInput', () => mod.StressMajorizationSolver.fromGraph(g16, { backtrackAlphas: [] })],
  ['sm/neg', 'InvalidInput', () => mod.StressMajorizationSolver.fromGraph(g16, { backtrackAlphas: [0.5, -0.1] })],
  ['sm/nan', 'NonFiniteValue', () => mod.StressMajorizationSolver.fromGraph(g16, { backtrackAlphas: [Number.NaN] })],
  ['proj1d/tol_neg', 'InvalidInput', () => mod.project1d(p1dArr, sc, { violationTol: -1 })],
  ['td/eps_neg', 'InvalidInput', () => new mod.TwinDeclutterer({ degenerateDiagEps: -1 })],
  ['prism/omega0', 'InvalidInput', () => new mod.PrismOverlapRemoval(hw, hh, { ssorOmega: 0 })],
  ['prism/maj0', 'InvalidInput', () => new mod.PrismOverlapRemoval(hw, hh, { innerMajorizationIters: 0 })],
  ['forbid/eps0', 'InvalidInput', () => new mod.ForbidOverlapRemoval(hw, hh, { sgd2Eps: 0 })],
  ['gtree/edge_neg', 'InvalidInput', () => new mod.GTreeOverlapRemoval(hw, hh, { minEdgeDist: -1 })],
  ['refine/wratio0', 'InvalidInput', () => new mod.SpatialIntruderRefiner(g16, { maxWeightRatio: 0 })],
  ['refine/bad_strategy', 'InvalidInput', () => new mod.SpatialIntruderRefiner(g16, { twoHopStrategy: { kind: 'bogus' } })],
  ['cl_ref/eps_neg', 'InvalidInput', () => new mod.ClusterRefineSolver(labels16, { geomEps: -1 })],
  ['sfc/order_gt_max', 'InvalidInput', () => new mod.SfcLayout(g16, { resolutionOrder: 9, maxOrder: 8 })],
  ['sfc/max16', 'InvalidInput', () => new mod.SfcLayout(g16, { maxOrder: 16 })],
  ['grip/pad', 'InvalidInput', () => new mod.GripSolver(g16, { treemapPadding: -0.1 })],
  ['backbone/tie', 'InvalidInput', () => new mod.BackboneSolver(g16, { weightTieEps: -1 })],
  ['sel/nan', 'NonFiniteValue', () => new mod.SelLayoutSolver(g16, { unassignedEntropySentinel: Number.NaN })],
  ['gib/eps_neg', 'InvalidInput', () => new mod.GroupInABoxSolver(g16, labels16, { geomEps: -1 })],
  ['fdeb/kp0', 'InvalidInput', () => new mod.FdebSolver(poly, { maxSpringAlphaKp: 0 })],
  ['fdeb/edge_len0', 'InvalidInput', () => new mod.FdebSolver(poly, { minEdgeLen: 0 })],
];
for (const [lbl, code, fn] of badCases) {
  expectCode(`wasm/${lbl}`, code, fn);
}

lSfc.free?.(); sfcGen.free?.(); svFdeb.free?.(); poly.free?.(); lFdeb.free?.();
td.free?.(); lTd.free?.(); lAxis.free?.(); gBb.free?.(); g16.free?.();
console.log(JSON.stringify(out));
"""


def run_cross_target_solver_config_options_validation_parity(
    eg: Any, wasm_pkg: pathlib.Path
) -> list[dict[str, Any]]:
    """Verify Python <-> WASM parity for migrated Wave 3-4 solver options and validation."""
    if not hasattr(eg, "ForceAtlas2Solver") or not hasattr(eg, "FdebSolver"):
        return []
    if resolve_wasm_entries(wasm_pkg) is None:
        return []

    t0 = time.perf_counter()
    py = _run_py_checks(eg)
    spec = {
        "g16_edges": py["g16_edges"],
        "g_bb_edges": py["g_bb_edges"],
        "labels16": py["labels16"],
        "hw": py["hw"],
        "hh": py["hh"],
    }
    ws = run_node_json(wasm_pkg, _NODE_SCRIPT, spec)

    max_diff = 0.0
    keys_tol: list[tuple[str, float]] = [
        ("fa2", 1e-4), ("linlog", 1e-4), ("fr", 1e-4), ("yh", 1e-4), ("gem", 1e-4),
        ("maxent", 1e-4), ("kk", 1e-4), ("sm", 1e-4),
        ("prism", 1e-4), ("forbid", 1e-4), ("gtree", 1e-4),
        ("refine", 1e-4), ("cl_ref", 1e-4), ("sfc", 1e-4), ("grip", 1e-4),
        ("backbone", 1e-4), ("sel_fr", 1e-4), ("sel_tfdp", 5e-4), ("gib", 1e-4),
        ("proj1d", 1e-5), ("proj_axis", 1e-5), ("td", 1e-5), ("fdeb", 1e-4),
    ]
    for key, tol in keys_tol:
        max_diff = max(max_diff, check_array_close(f"cfg/{key}", py[key], ws[key], tol))

    return [{
        "case": "cross_target_solver_config_options_validation_py_vs_wasm",
        "status": "pass",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "max_diff": round(max_diff, 12),
    }]
