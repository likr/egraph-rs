"""Cross-target Python <-> WASM parity for PerplexityConfig, IbUmap, TsNet, GuMap, PaCMAP, SnapTFdp, and Sgd2 options."""

from __future__ import annotations

import pathlib
import time
from typing import Any

from parity.common import (
    bind_call,
    check_array_close,
    make_grid_edges,
    make_grid_star_graph_spec,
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

    n_gs, edges_gs = make_grid_star_graph_spec()
    g_gs = eg.Graph.from_edges(n_gs, edges_gs, directed=False, sanitize=True)
    knn_gs = eg.partial_bfs_knn(g_gs, k=6, seed=42)
    knn_gs20 = eg.partial_bfs_knn(g_gs, k=20, seed=42)

    # 1. PerplexityConfig functions: omitted == explicit defaults AND custom options
    nw_def = eg.compute_nodewise_2hop_perplexities(g_gs)
    nw_exp = eg.compute_nodewise_2hop_perplexities(g_gs, c=0.9, min_perplexity=5.0, max_perplexity=1200.0)
    assert list(nw_def) == list(nw_exp)
    nw_cust = eg.compute_nodewise_2hop_perplexities(g_gs, c=1.1, min_perplexity=3.0, max_perplexity=500.0)

    med_def = float(eg.compute_median_2hop_perplexity(g_gs))
    med_exp = float(eg.compute_median_2hop_perplexity(g_gs, c=1.5, min_perplexity=15.0, max_perplexity=1200.0))
    assert med_def == med_exp
    med_cust = float(eg.compute_median_2hop_perplexity(g_gs, c=1.2, min_perplexity=10.0, max_perplexity=400.0))

    kp_def = eg.compute_knn_probabilities(knn_gs, nw_def)
    kp_exp = eg.compute_knn_probabilities(
        knn_gs, nw_def, power=2.0, sigma_iters=50, sigma_tolerance=1e-5, min_prob_sum=1e-12, perplexity_margin=0.01
    )
    assert list(kp_def.values()) == list(kp_exp.values())
    kp_cust = eg.compute_knn_probabilities(knn_gs, nw_cust, min_prob_sum=1e-6, perplexity_margin=0.05)

    fz_def = eg.compute_fuzzy_simplicial_set(knn_gs)
    fz_exp = eg.compute_fuzzy_simplicial_set(knn_gs, sigma_iters=64, sigma_tolerance=1e-5, fuzzy_threshold=1e-7)
    assert list(fz_def.values()) == list(fz_exp.values())
    fz_cust = eg.compute_fuzzy_simplicial_set(knn_gs, fuzzy_threshold=1e-3)

    ab_def = eg.find_ab_params(0.1, 1.0)
    ab_exp = eg.find_ab_params(0.1, 1.0, ab_fit_num_samples=300)
    assert ab_def == ab_exp
    ab_cust = eg.find_ab_params(0.1, 1.0, ab_fit_num_samples=150)

    for lbl, fn in (
        ("perp/c0", bind_call(eg.compute_nodewise_2hop_perplexities, g_gs, c=0.0)),
        ("perp/min0", bind_call(eg.compute_median_2hop_perplexity, g_gs, min_perplexity=0.0)),
        ("perp/max_lt_min", bind_call(eg.compute_nodewise_2hop_perplexities, g_gs, min_perplexity=10.0, max_perplexity=5.0)),
        ("knn_prob/min_sum0", bind_call(eg.compute_knn_probabilities, knn_gs, nw_def, min_prob_sum=0.0)),
        ("knn_prob/margin_neg", bind_call(eg.compute_knn_probabilities, knn_gs, nw_def, perplexity_margin=-0.01)),
        ("fuzzy/neg_thresh", bind_call(eg.compute_fuzzy_simplicial_set, knn_gs, fuzzy_threshold=-0.1)),
        ("ab/samples0", bind_call(eg.find_ab_params, 0.1, 1.0, ab_fit_num_samples=0)),
    ):
        _assert_py_err(f"py/{lbl}", eg.InvalidInputError, fn)

    # 2. IbUmapSolver: 60-node degree-10 circulant graph (> 32 pure 2-hop neighbors/node)
    n_circ = 60
    edges_circ = [(i, (i + d) % n_circ) for i in range(n_circ) for d in (1, 3, 8, 14, 23)]
    g_circ = eg.Graph.from_edges(n_circ, edges_circ, directed=False, sanitize=True)

    def run_ib(g_in: Any, **kw: Any) -> Any:
        lay = eg.Layout2d.init(g_in.num_nodes, seed=17, dtype=eg.Dtype.Float32)
        eg.IbUmapSolver(g_in, iterations=4, seed=42, dtype=eg.Dtype.Float32, **kw).run(lay)
        return lay.coords(copy=True).ravel()

    ib_def = run_ib(g_circ)
    ib_exp32 = run_ib(g_circ, max_2hop_per_node=32, repulsive_eps=0.05)
    ib_30 = run_ib(g_circ, max_2hop_per_node=30)
    ib_eps = run_ib(g_circ, repulsive_eps=0.2)
    assert np.array_equal(ib_def, ib_exp32), "IbUmap default must match max_2hop_per_node=32, repulsive_eps=0.05"
    assert not np.allclose(ib_def, ib_30), "IbUmap max_2hop_per_node=30 must diverge from default 32 on circulant graph"
    assert not np.allclose(ib_def, ib_eps), "IbUmap repulsive_eps=0.2 must diverge from default 0.05"

    g16_edges = make_grid_edges(4, 4)
    g16 = eg.Graph.from_edges(16, g16_edges, directed=False, sanitize=True)
    ib_cust = run_ib(
        g16,
        backend=eg.FieldRepulsionBackend.BarnesHut,
        tier2_margin=1.25,
        min_dist_sq_clamp=1e-6,
        eps_dist=1e-5,
        sigma_iters=32,
        sigma_tolerance=1e-4,
        quadtree_max_depth=16,
        coincident_dist_sq=1e-10,
    )

    # 3. TsNetSolver, GuMapSolver, PacmapGraphSolver, SnapTFdpSolver, Sgd2Solver
    l_ts = eg.Layout2d.init(16, seed=17, dtype=eg.Dtype.Float32)
    sv_ts = eg.TsNetSolver.pure_2hop(
        g16,
        backend=eg.TsNetBackend.FitFft,
        learning_rate=eg.tsnet_linear_lr(16, divisor=3.0),
        stage_iterations=(2, 2, 2),
        min_lambda_sum=1e-8,
        min_total_z=1e-10,
        entropy_min_dist=1e-10,
        quadtree_max_depth=16,
        coincident_dist_sq=1e-10,
        perplexity_c=1.0,
        min_perplexity=4.0,
        max_perplexity=800.0,
        power=1.5,
        sigma_iters=30,
        sigma_tolerance=1e-4,
        seed=42,
        dtype=eg.Dtype.Float32,
    )
    sv_ts.run(l_ts)
    ts_coords = l_ts.coords(copy=True).ravel()
    ts_backend = int(sv_ts.resolved_backend)

    # TsNetSolver.from_graph_partial_bfs & from_knn default equivalence (k=15, uniform_perplexity=15.0)
    def run_ts_gs(solver: Any) -> Any:
        lay = eg.Layout2d.init(n_gs, seed=17, dtype=eg.Dtype.Float32)
        solver.run(lay)
        return lay.coords(copy=True).ravel()

    bfs_def = run_ts_gs(eg.TsNetSolver.from_graph_partial_bfs(
        g_gs, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32
    ))
    bfs_exp15 = run_ts_gs(eg.TsNetSolver.from_graph_partial_bfs(
        g_gs, k=15, uniform_perplexity=15.0, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32
    ))
    bfs_30 = run_ts_gs(eg.TsNetSolver.from_graph_partial_bfs(
        g_gs, k=30, uniform_perplexity=30.0, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32
    ))
    assert np.array_equal(bfs_def, bfs_exp15), "TsNet.from_graph_partial_bfs default must equal k=15, uniform_perplexity=15.0"
    assert not np.allclose(bfs_def, bfs_30), "TsNet.from_graph_partial_bfs default (15) must diverge from (30)"

    knn_def = run_ts_gs(eg.TsNetSolver.from_knn(
        knn_gs20, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32
    ))
    knn_exp15 = run_ts_gs(eg.TsNetSolver.from_knn(
        knn_gs20, uniform_perplexity=15.0, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32
    ))
    knn_30 = run_ts_gs(eg.TsNetSolver.from_knn(
        knn_gs20, uniform_perplexity=30.0, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32
    ))
    assert np.array_equal(knn_def, knn_exp15), "TsNet.from_knn default must equal uniform_perplexity=15.0"
    assert not np.allclose(knn_def, knn_30), "TsNet.from_knn default (15.0) must diverge from 30.0"

    l_gm = eg.Layout2d.init(16, seed=17, dtype=eg.Dtype.Float32)
    eg.GuMapSolver.from_graph_dog(
        g16,
        iterations=8,
        learning_rate=0.2,
        tier2_margin=1.25,
        min_dist_sq_clamp=1e-6,
        repulsive_dist_sq_eps=1e-3,
        grad_clamp=2.5,
        eps_dist=1e-5,
        sigma_iters=32,
        sigma_tolerance=1e-4,
        seed=42,
        dtype=eg.Dtype.Float32,
    ).run(l_gm)
    gm_coords = l_gm.coords(copy=True).ravel()

    l_pm = eg.Layout2d.init(16, seed=17, dtype=eg.Dtype.Float32)
    eg.PacmapGraphSolver(
        g16,
        n_neighbors=4,
        phase_iterations=(2, 2, 3),
        adam_beta1=0.85,
        adam_beta2=0.99,
        adam_eps=1e-6,
        seed=42,
        dtype=eg.Dtype.Float32,
    ).run(l_pm)
    pm_coords = l_pm.coords(copy=True).ravel()

    l_sn = eg.Layout2d.init(16, seed=17, dtype=eg.Dtype.Float32)
    eg.SnapTFdpSolver(
        g16, iterations=8, max_attr_step=0.35, max_rep_step=0.4, seed=42, dtype=eg.Dtype.Float32
    ).run(l_sn)
    sn_coords = l_sn.coords(copy=True).ravel()

    l_sgd2 = eg.Layout2d.init(16, seed=17, dtype=eg.Dtype.Float32)
    sv_sgd2 = eg.Sgd2Solver(
        g16, iterations=6, eps=0.02, step_scale=0.8, batch_size=8, damping=1e-3, seed=77, dtype=eg.Dtype.Float32
    )
    assert sv_sgd2.iterations == 6 and sv_sgd2.total_iterations == 6 and sv_sgd2.seed == 77
    assert sv_sgd2.batch_size == 8
    sv_sgd2.run(l_sgd2)
    sgd2_coords = l_sgd2.coords(copy=True).ravel()

    # Fail-fast validation parity
    for lbl, fn in (
        ("ib/qt0", bind_call(eg.IbUmapSolver, g16, backend=eg.FieldRepulsionBackend.BarnesHut, quadtree_max_depth=0)),
        ("ib/rep_neg", bind_call(eg.IbUmapSolver, g16, repulsive_eps=-0.1)),
        ("ib/tier2", bind_call(eg.IbUmapSolver, g16, tier2_margin=0.0)),
        ("ts/min_lam_neg", bind_call(eg.TsNetSolver.pure_2hop, g16, stage_iterations=(2, 2, 2), min_lambda_sum=-1.0)),
        ("ts/min_z0", bind_call(eg.TsNetSolver.pure_2hop, g16, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), min_total_z=0.0)),
        ("ts/qt_depth0", bind_call(eg.TsNetSolver.pure_2hop, g16, backend=eg.TsNetBackend.BarnesHut, stage_iterations=(2, 2, 2), quadtree_max_depth=0)),
        ("gm/grad0", bind_call(eg.GuMapSolver.from_graph_dog, g16, grad_clamp=0.0)),
        ("gm/rep_neg", bind_call(eg.GuMapSolver.from_graph_dog, g16, repulsive_dist_sq_eps=-1.0)),
        ("pm/beta1_1", bind_call(eg.PacmapGraphSolver, g16, adam_beta1=1.0)),
        ("pm/eps0", bind_call(eg.PacmapGraphSolver, g16, adam_eps=0.0)),
        ("sn/attr0", bind_call(eg.SnapTFdpSolver, g16, max_attr_step=0.0)),
        ("sn/rep_neg", bind_call(eg.SnapTFdpSolver, g16, max_rep_step=-0.1)),
        ("sgd2/batch0", bind_call(eg.Sgd2Solver, g16, batch_size=0)),
        ("sgd2/damp_neg", bind_call(eg.Sgd2Solver, g16, damping=-1.0)),
    ):
        _assert_py_err(f"py/{lbl}", eg.InvalidInputError, fn)

    return {
        "n_gs": n_gs,
        "edges_gs": [int(v) for e in edges_gs for v in e],
        "n_circ": n_circ,
        "edges_circ": [int(v) for e in edges_circ for v in e],
        "g16_edges": [int(v) for e in g16_edges for v in e],
        "nw_cust": nw_cust,
        "med_cust": med_cust,
        "kp_cust": kp_cust.values(),
        "fz_cust": fz_cust.values(),
        "ab_cust": list(ab_cust),
        "ib_def": ib_def,
        "ib_30": ib_30,
        "ib_eps": ib_eps,
        "ib_cust": ib_cust,
        "ts_coords": ts_coords,
        "ts_backend": ts_backend,
        "bfs_def": bfs_def,
        "knn_def": knn_def,
        "gm_coords": gm_coords,
        "pm_coords": pm_coords,
        "sn_coords": sn_coords,
        "sgd2_coords": sgd2_coords,
        "sgd2_getters": {
            "eps": float(sv_sgd2.eps),
            "step_scale": float(sv_sgd2.step_scale),
            "batch_size": int(sv_sgd2.batch_size),
            "damping": float(sv_sgd2.damping),
            "total_iterations": int(sv_sgd2.total_iterations or 0),
        },
    }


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

const gGs = mod.Graph.fromEdgeList(spec.n_gs, new Uint32Array(spec.edges_gs));
const knnGs = mod.partialBfsKnn(gGs, 6, 42);
const knnGs20 = mod.partialBfsKnn(gGs, 20, 42);
const nwDef = mod.computeNodewise2hopPerplexities(gGs);
const nwExp = mod.computeNodewise2hopPerplexities(gGs, { c: 0.9, minPerplexity: 5.0, maxPerplexity: 1200.0 });
assert.deepEqual(Array.from(nwDef), Array.from(nwExp));
const nwCust = mod.computeNodewise2hopPerplexities(gGs, { c: 1.1, minPerplexity: 3.0, maxPerplexity: 500.0 });
const medDef = mod.computeMedian2hopPerplexity(gGs);
const medExp = mod.computeMedian2hopPerplexity(gGs, { c: 1.5, minPerplexity: 15.0, maxPerplexity: 1200.0 });
assert.equal(medDef, medExp);
const medCust = mod.computeMedian2hopPerplexity(gGs, { c: 1.2, minPerplexity: 10.0, maxPerplexity: 400.0 });
const kpCust = mod.computeKnnProbabilities(knnGs, nwCust, { minProbSum: 1e-6, perplexityMargin: 0.05 });
const fzCust = mod.computeFuzzySimplicialSet(knnGs, { fuzzyThreshold: 1e-3 });
const abDef = Array.from(mod.findAbParams(0.1, 1.0));
const abExp = Array.from(mod.findAbParams(0.1, 1.0, { abFitNumSamples: 300 }));
assert.deepEqual(abDef, abExp);
const abCust = Array.from(mod.findAbParams(0.1, 1.0, { abFitNumSamples: 150 }));

expectCode('wasm/perp/c0', 'InvalidInput', () => mod.computeNodewise2hopPerplexities(gGs, { c: 0.0 }));
expectCode('wasm/perp/min0', 'InvalidInput', () => mod.computeMedian2hopPerplexity(gGs, { minPerplexity: 0.0 }));
expectCode('wasm/perp/max', 'InvalidInput', () => mod.computeNodewise2hopPerplexities(gGs, { minPerplexity: 10.0, maxPerplexity: 5.0 }));
expectCode('wasm/kp/sum0', 'InvalidInput', () => mod.computeKnnProbabilities(knnGs, nwDef, { minProbSum: 0.0 }));
expectCode('wasm/kp/margin_neg', 'InvalidInput', () => mod.computeKnnProbabilities(knnGs, nwDef, { perplexityMargin: -0.01 }));
expectCode('wasm/fz/neg', 'InvalidInput', () => mod.computeFuzzySimplicialSet(knnGs, { fuzzyThreshold: -0.1 }));
expectCode('wasm/ab/samples0', 'InvalidInput', () => mod.findAbParams(0.1, 1.0, { abFitNumSamples: 0 }));

const gCirc = mod.Graph.fromEdgeList(spec.n_circ, new Uint32Array(spec.edges_circ));
const runIb = (gIn, opts) => {
  const lay = mod.Layout2d.init(gIn.numNodes(), { seed: 17 });
  const sv = new mod.IbUmapSolver(gIn, { iterations: 4, seed: 42, ...opts });
  sv.run(lay);
  const res = Array.from(lay.coordsView());
  sv.free?.(); lay.free?.();
  return res;
};
const ibDef = runIb(gCirc, {});
const ibExp32 = runIb(gCirc, { max2hopPerNode: 32, repulsiveEps: 0.05 });
assert.deepEqual(ibDef, ibExp32);
const ib30 = runIb(gCirc, { max2hopPerNode: 30 });
const ibEps = runIb(gCirc, { repulsiveEps: 0.2 });

const g16 = mod.Graph.fromEdgeList(16, new Uint32Array(spec.g16_edges));
const ibCust = runIb(g16, {
  backend: mod.FieldRepulsionBackend.BarnesHut, tier2Margin: 1.25, minDistSqClamp: 1e-6,
  epsDist: 1e-5, sigmaIters: 32, sigmaTolerance: 1e-4, quadtreeMaxDepth: 16, coincidentDistSq: 1e-10,
});

const lTs = mod.Layout2d.init(16, { seed: 17 });
const svTs = mod.TsNetSolver.pure2Hop(g16, {
  backend: mod.TsNetBackend.FitFft, learningRate: mod.tsnetLinearLr(16, 3.0), stageIterations: [2, 2, 2], minLambdaSum: 1e-8,
  minTotalZ: 1e-10, entropyMinDist: 1e-10, quadtreeMaxDepth: 16,
  coincidentDistSq: 1e-10, perplexityC: 1.0, minPerplexity: 4.0, maxPerplexity: 800.0,
  power: 1.5, sigmaIters: 30, sigmaTolerance: 1e-4, seed: 42,
});
svTs.run(lTs);
const tsBackend = svTs.resolvedBackend;
const tsCoords = Array.from(lTs.coordsView());

const runTsGs = (sv) => {
  const lay = mod.Layout2d.init(spec.n_gs, { seed: 17 });
  sv.run(lay);
  const res = Array.from(lay.coordsView());
  sv.free?.(); lay.free?.();
  return res;
};
const bfsDef = runTsGs(mod.TsNetSolver.fromGraphPartialBfs(gGs, { backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42 }));
const bfsExp15 = runTsGs(mod.TsNetSolver.fromGraphPartialBfs(gGs, { k: 15, uniformPerplexity: 15.0, backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42 }));
const bfs30 = runTsGs(mod.TsNetSolver.fromGraphPartialBfs(gGs, { k: 30, uniformPerplexity: 30.0, backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42 }));
assert.deepEqual(bfsDef, bfsExp15);
assert.ok(bfsDef.some((v, i) => Math.abs(v - bfs30[i]) > 1e-6), 'WASM fromGraphPartialBfs default must diverge from k=30, uniformPerplexity=30');
{
  const lNoOpt = mod.Layout2d.init(spec.n_gs, { seed: 17 });
  const lOpt15 = mod.Layout2d.init(spec.n_gs, { seed: 17 });
  const sNoOpt = mod.TsNetSolver.fromGraphPartialBfs(gGs);
  const sOpt15 = mod.TsNetSolver.fromGraphPartialBfs(gGs, { k: 15, uniformPerplexity: 15.0 });
  sNoOpt.step(lNoOpt); sOpt15.step(lOpt15);
  assert.deepEqual(Array.from(lNoOpt.coordsView()), Array.from(lOpt15.coordsView()));
  sNoOpt.free?.(); sOpt15.free?.(); lNoOpt.free?.(); lOpt15.free?.();
}

const knnDef = runTsGs(mod.TsNetSolver.fromKnn(knnGs20, { backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42 }));
const knnExp15 = runTsGs(mod.TsNetSolver.fromKnn(knnGs20, { uniformPerplexity: 15.0, backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42 }));
const knn30 = runTsGs(mod.TsNetSolver.fromKnn(knnGs20, { uniformPerplexity: 30.0, backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42 }));
assert.deepEqual(knnDef, knnExp15);
assert.ok(knnDef.some((v, i) => Math.abs(v - knn30[i]) > 1e-6), 'WASM fromKnn default must diverge from uniformPerplexity=30');
{
  const lNoOpt = mod.Layout2d.init(spec.n_gs, { seed: 17 });
  const lOpt15 = mod.Layout2d.init(spec.n_gs, { seed: 17 });
  const sNoOpt = mod.TsNetSolver.fromKnn(knnGs20);
  const sOpt15 = mod.TsNetSolver.fromKnn(knnGs20, { uniformPerplexity: 15.0 });
  sNoOpt.step(lNoOpt); sOpt15.step(lOpt15);
  assert.deepEqual(Array.from(lNoOpt.coordsView()), Array.from(lOpt15.coordsView()));
  sNoOpt.free?.(); sOpt15.free?.(); lNoOpt.free?.(); lOpt15.free?.();
}

const lGm = mod.Layout2d.init(16, { seed: 17 });
const svGm = mod.GuMapSolver.fromGraphDog(g16, {
  iterations: 8, learningRate: 0.2, tier2Margin: 1.25, minDistSqClamp: 1e-6, repulsiveDistSqEps: 1e-3,
  gradClamp: 2.5, epsDist: 1e-5, sigmaIters: 32, sigmaTolerance: 1e-4, seed: 42,
});
svGm.run(lGm);
const gmCoords = Array.from(lGm.coordsView());

const lPm = mod.Layout2d.init(16, { seed: 17 });
const svPm = new mod.PacmapGraphSolver(g16, {
  nNeighbors: 4, phaseIterations: [2, 2, 3], adamBeta1: 0.85, adamBeta2: 0.99, adamEps: 1e-6, seed: 42,
});
svPm.run(lPm);
const pmCoords = Array.from(lPm.coordsView());

const lSn = mod.Layout2d.init(16, { seed: 17 });
const svSn = new mod.SnapTFdpSolver(g16, { iterations: 8, maxAttrStep: 0.35, maxRepStep: 0.4, seed: 42 });
svSn.run(lSn);
const snCoords = Array.from(lSn.coordsView());

const lSgd2 = mod.Layout2d.init(16, { seed: 17 });
const svSgd2 = new mod.Sgd2Solver(g16, { iterations: 6, eps: 0.02, stepScale: 0.8, batchSize: 8, damping: 1e-3, seed: 77 });
const sgd2Getters = {
  eps: svSgd2.eps, stepScale: svSgd2.stepScale, batchSize: svSgd2.batchSize,
  damping: svSgd2.damping, totalIterations: svSgd2.totalIterations,
};
svSgd2.run(lSgd2);
const sgd2Coords = Array.from(lSgd2.coordsView());

expectCode('wasm/ib/qt0', 'InvalidInput', () => new mod.IbUmapSolver(g16, { backend: mod.FieldRepulsionBackend.BarnesHut, quadtreeMaxDepth: 0 }));
expectCode('wasm/ib/rep', 'InvalidInput', () => new mod.IbUmapSolver(g16, { repulsiveEps: -0.1 }));
expectCode('wasm/ib/tier2', 'InvalidInput', () => new mod.IbUmapSolver(g16, { tier2Margin: 0.0 }));
expectCode('wasm/ts/lam', 'InvalidInput', () => mod.TsNetSolver.pure2Hop(g16, { stageIterations: [2, 2, 2], minLambdaSum: -1 }));
expectCode('wasm/ts/min_z0', 'InvalidInput', () => mod.TsNetSolver.pure2Hop(g16, { backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], minTotalZ: 0 }));
expectCode('wasm/ts/qt0', 'InvalidInput', () => mod.TsNetSolver.pure2Hop(g16, { backend: mod.TsNetBackend.BarnesHut, stageIterations: [2, 2, 2], quadtreeMaxDepth: 0 }));
expectCode('wasm/gm/grad0', 'InvalidInput', () => mod.GuMapSolver.fromGraphDog(g16, { gradClamp: 0 }));
expectCode('wasm/gm/rep', 'InvalidInput', () => mod.GuMapSolver.fromGraphDog(g16, { repulsiveDistSqEps: -1 }));
expectCode('wasm/pm/b1', 'InvalidInput', () => new mod.PacmapGraphSolver(g16, { adamBeta1: 1.0 }));
expectCode('wasm/pm/eps0', 'InvalidInput', () => new mod.PacmapGraphSolver(g16, { adamEps: 0 }));
expectCode('wasm/sn/attr0', 'InvalidInput', () => new mod.SnapTFdpSolver(g16, { maxAttrStep: 0 }));
expectCode('wasm/sn/rep', 'InvalidInput', () => new mod.SnapTFdpSolver(g16, { maxRepStep: -0.1 }));
expectCode('wasm/sgd2/batch0', 'InvalidInput', () => new mod.Sgd2Solver(g16, { batchSize: 0 }));
expectCode('wasm/sgd2/damp', 'InvalidInput', () => new mod.Sgd2Solver(g16, { damping: -1 }));

const out = {
  nwCust: Array.from(nwCust), medCust, kpCust: Array.from(kpCust.values()),
  fzCust: Array.from(fzCust.values()), abCust,
  ibDef, ib30, ibEps, ibCust,
  tsBackend, tsCoords, bfsDef, knnDef, gmCoords, pmCoords, snCoords, sgd2Coords, sgd2Getters,
};
svSgd2.free?.(); lSgd2.free?.(); svSn.free?.(); lSn.free?.(); svPm.free?.(); lPm.free?.();
svGm.free?.(); lGm.free?.(); svTs.free?.(); lTs.free?.();
g16.free?.(); gCirc.free?.(); fzCust.free?.(); kpCust.free?.(); knnGs20.free?.(); knnGs.free?.(); gGs.free?.();
console.log(JSON.stringify(out));
"""


def run_cross_target_neighborhood_umap_tsnet_options_parity(
    eg: Any, wasm_pkg: pathlib.Path
) -> list[dict[str, Any]]:
    """Verify Python <-> WASM parity for PerplexityConfig, IbUmap=32, TsNet, GuMap, PaCMAP, SnapTFdp, and Sgd2 options."""
    if not hasattr(eg, "IbUmapSolver") or not hasattr(eg, "Sgd2Solver"):
        return []
    if resolve_wasm_entries(wasm_pkg) is None:
        return []

    t0 = time.perf_counter()
    py = _run_py_checks(eg)
    spec = {
        "n_gs": py["n_gs"],
        "edges_gs": py["edges_gs"],
        "n_circ": py["n_circ"],
        "edges_circ": py["edges_circ"],
        "g16_edges": py["g16_edges"],
    }
    ws = run_node_json(wasm_pkg, _NODE_SCRIPT, spec)

    max_diff = 0.0
    max_diff = max(max_diff, check_array_close("perp/nw_cust", py["nw_cust"], ws["nwCust"], 1e-12))
    max_diff = max(max_diff, check_array_close("perp/med_cust", [py["med_cust"]], [ws["medCust"]], 1e-12))
    max_diff = max(max_diff, check_array_close("perp/kp_cust", py["kp_cust"], ws["kpCust"], 1e-12))
    max_diff = max(max_diff, check_array_close("perp/fz_cust", py["fz_cust"], ws["fzCust"], 1e-12))
    max_diff = max(max_diff, check_array_close("perp/ab_cust", py["ab_cust"], ws["abCust"], 1e-10))

    max_diff = max(max_diff, check_array_close("ib/def32", py["ib_def"], ws["ibDef"], 1e-4))
    max_diff = max(max_diff, check_array_close("ib/cap30", py["ib_30"], ws["ib30"], 1e-4))
    max_diff = max(max_diff, check_array_close("ib/eps02", py["ib_eps"], ws["ibEps"], 1e-4))
    max_diff = max(max_diff, check_array_close("ib/cust", py["ib_cust"], ws["ibCust"], 1e-4))

    assert py["ts_backend"] == ws["tsBackend"]
    max_diff = max(max_diff, check_array_close("ts/cust", py["ts_coords"], ws["tsCoords"], 5e-4))
    max_diff = max(max_diff, check_array_close("ts/bfs_def15", py["bfs_def"], ws["bfsDef"], 1e-4))
    max_diff = max(max_diff, check_array_close("ts/knn_def15", py["knn_def"], ws["knnDef"], 1e-4))
    max_diff = max(max_diff, check_array_close("gm/cust", py["gm_coords"], ws["gmCoords"], 1e-4))
    max_diff = max(max_diff, check_array_close("pm/cust", py["pm_coords"], ws["pmCoords"], 1e-4))
    max_diff = max(max_diff, check_array_close("sn/cust", py["sn_coords"], ws["snCoords"], 1e-4))
    max_diff = max(max_diff, check_array_close("sgd2/cust", py["sgd2_coords"], ws["sgd2Coords"], 1e-4))

    g_py = py["sgd2_getters"]
    g_ws = ws["sgd2Getters"]
    assert g_py["batch_size"] == g_ws["batchSize"] == 8
    assert g_py["total_iterations"] == g_ws["totalIterations"] == 6
    max_diff = max(max_diff, check_array_close("sgd2/eps", [g_py["eps"]], [g_ws["eps"]], 1e-12))
    max_diff = max(max_diff, check_array_close("sgd2/step_scale", [g_py["step_scale"]], [g_ws["stepScale"]], 1e-12))
    max_diff = max(max_diff, check_array_close("sgd2/damping", [g_py["damping"]], [g_ws["damping"]], 1e-12))

    return [{
        "case": "cross_target_neighborhood_umap_tsnet_options_py_vs_wasm",
        "status": "pass",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "max_diff": round(max_diff, 12),
    }]
