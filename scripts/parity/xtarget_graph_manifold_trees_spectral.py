"""Cross-target Python <-> WASM parity for Graph, ManifoldLayout2d, ArenaOctree3d, DynamicKdTree, and spectral options."""

from __future__ import annotations

import math
import pathlib
import time
from typing import Any

from parity.common import (
    bind_call,
    check_array_close,
    make_asymmetric_coords,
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

    # 1. Graph from_csr / from_edge_list roundtrip + invalid CSR errors
    indptr_u = np.array([0, 2, 3, 5, 5], dtype=np.uint32)
    indices_u = np.array([2, 1, 0, 0, 2], dtype=np.uint32)
    weights_u = np.array([2.5, 1.5, 1.5, 2.5, 3.0], dtype=np.float32)
    g_csr = eg.Graph.from_csr(indptr_u, indices_u, weights_u, directed=False, sanitize=True, weight_dtype=eg.Dtype.Float32)
    g_dir = eg.Graph.from_edge_list(
        4, np.array([[2, 0], [0, 1], [1, 2]], dtype=np.uint32), np.array([1.25, 0.75, 2.5], dtype=np.float32),
        directed=True, sanitize=True, weight_dtype=eg.Dtype.Float32,
    )
    g_csr_w = g_csr.weights()
    g_dir_w = g_dir.weights()
    assert g_csr_w is not None and g_dir_w is not None
    assert g_csr.weight_dtype == eg.Dtype.Float32 and g_dir.weight_dtype == eg.Dtype.Float32
    assert len(g_csr) == 4 and g_csr.is_weighted and not g_csr.is_directed and g_dir.is_directed and g_dir.is_weighted

    _assert_py_err("py/graph/empty_indptr", eg.InvalidCsrError, bind_call(eg.Graph.from_csr, [], []))
    _assert_py_err("py/graph/nonzero_indptr0", eg.InvalidCsrError, bind_call(eg.Graph.from_csr, [1, 1], []))
    _assert_py_err("py/graph/nonmono_indptr", eg.InvalidCsrError, bind_call(eg.Graph.from_csr, [0, 2, 1], [1, 0]))
    _assert_py_err("py/graph/oob_indptr_end", eg.InvalidCsrError, bind_call(eg.Graph.from_csr, [0, 5], [0]))
    _assert_py_err("py/graph/weight_len_mismatch", eg.DimensionMismatchError, bind_call(eg.Graph.from_csr, [0, 1, 2], [1, 0], [1.0]))
    _assert_py_err("py/graph/oob_neighbor", eg.IndexOutOfBoundsError, bind_call(eg.Graph.from_csr, [0, 1, 1], [5]))
    _assert_py_err("py/graph/oob_degree", eg.IndexOutOfBoundsError, bind_call(g_csr.degree, 99))
    _assert_py_err("py/graph/nan_weight", eg.NonFiniteValueError, bind_call(eg.Graph.from_csr, [0, 1, 2], [1, 0], [float("nan"), 1.0]))
    _assert_py_err("py/graph/inf_edge_weight", eg.NonFiniteValueError, bind_call(eg.Graph.from_edge_list, 2, [[0, 1]], [float("inf")]))

    # 2. ManifoldLayout2d poincare_eps / metric() / precision bounds / rollback
    ml32 = eg.ManifoldLayout2d.hyperbolic_poincare(3, dtype=eg.Dtype.Float32)
    def_eps = float(ml32.poincare_eps)
    assert math.isclose(def_eps, 1e-4, rel_tol=1e-6)
    metric_py = ml32.metric()
    assert isinstance(metric_py, tuple) and len(metric_py) == 2
    ml32.set_point(0, 0.2, 0.1)
    ml32.set_point(1, -0.15, 0.25)
    ml32.set_point(2, 0.0, -0.3)
    ml32.set_poincare_eps(5e-4)
    assert math.isclose(ml32.poincare_eps, 5e-4, rel_tol=1e-6)
    ml_copy = ml32.copy()
    ml_copy.poincare_eps = 1e-3
    assert math.isclose(ml_copy.poincare_eps, 1e-3, rel_tol=1e-6)
    ml_dist = float(ml32.geodesic_distance(0, 1))
    for bad_eps in (0.0, -0.1, 0.5, 1.0, 1e-50, 0.499999999):
        _assert_py_err(f"py/manifold/bad_eps/{bad_eps}", eg.InvalidInputError, bind_call(ml32.set_poincare_eps, bad_eps))
    for nf_eps in (float("nan"), float("inf")):
        _assert_py_err(f"py/manifold/nf_eps/{nf_eps}", eg.NonFiniteValueError, bind_call(ml32.set_poincare_eps, nf_eps))
    assert math.isclose(ml32.poincare_eps, 5e-4, rel_tol=1e-6), "poincare_eps must roll back on error"
    ml64 = eg.ManifoldLayout2d.hyperbolic_poincare(2, dtype=eg.Dtype.Float64)
    ml64.set_poincare_eps(1e-12)
    assert math.isclose(ml64.poincare_eps, 1e-12, rel_tol=1e-12)

    # 3. ArenaOctree3d deep traversal + getters/setters + repulsion + validation
    oct_pts = np.array(
        [[0.0, 0.0, 0.0], [1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [1e-5, 1e-5, 1e-5], [1.0, 1.0, 1.0], [-0.5, 0.25, -0.75]],
        dtype=np.float32,
    )
    octree = eg.ArenaOctree3d(
        dtype=eg.Dtype.Float32, max_depth=64, coincident_dist_sq=0.0, entropy_min_dist=1e-5, traversal_stack_cap=1
    )
    assert octree.max_depth == 64 and octree.coincident_dist_sq == 0.0 and octree.traversal_stack_cap == 1
    assert math.isclose(octree.entropy_min_dist, 1e-5, rel_tol=1e-5)
    octree.max_depth = 48
    octree.max_depth = 64
    octree.traversal_stack_cap = 2
    octree.traversal_stack_cap = 1
    octree.build(oct_pts)
    oct_coul = octree.compute_coulomb_repulsion(theta=0.5, eps_sq=1e-6).ravel()
    oct_maxent = octree.compute_maxent_repulsion(2.0, theta=0.5, eps_sq=1e-6).ravel()
    oct_kl, _ = octree.compute_kl_repulsion(theta=0.5)
    oct_ent = octree.compute_entropy_repulsion(theta=0.5, epsilon_r=0.05).ravel()

    _assert_py_err("py/oct/max_depth0", eg.InvalidInputError, bind_call(eg.ArenaOctree3d, max_depth=0))
    _assert_py_err("py/oct/stack_cap0", eg.InvalidInputError, bind_call(eg.ArenaOctree3d, traversal_stack_cap=0))
    _assert_py_err("py/oct/neg_coinc", eg.InvalidInputError, bind_call(eg.ArenaOctree3d, coincident_dist_sq=-1.0))
    _assert_py_err("py/oct/neg_ent", eg.InvalidInputError, bind_call(eg.ArenaOctree3d, entropy_min_dist=-1.0))
    _assert_py_err("py/oct/nan_coinc", eg.NonFiniteValueError, bind_call(eg.ArenaOctree3d, coincident_dist_sq=float("nan")))

    # 4. DynamicKdTree Proxy / fromLayoutNd / fromFlat / setters / queries
    asym_2d = make_asymmetric_coords(12)
    kd_coords = np.array([[x, y, 0.3 * x - 0.2 * y] for x, y in asym_2d], dtype=np.float32)
    kd_nd = eg.LayoutNd.from_coords(kd_coords)
    kd = eg.DynamicKdTree(kd_nd, leaf_size=3)
    assert kd.leaf_size == 3
    kd.leaf_size = 1
    assert kd.leaf_size == 1
    kd_q = [0.25, -0.15, 0.05]
    kd_kn_idx, kd_kn_d2 = kd.k_nearest(kd_q, 4)
    kd_rad_idx, kd_rad_d2 = kd.within_radius(kd_q, 1.2)
    _assert_py_err("py/kdtree/leaf0", eg.InvalidInputError, bind_call(eg.DynamicKdTree, kd_nd, leaf_size=0))

    # 5. SpectrumEstimateConfig / CsrMatrix / LanczosEigen / KorenSpectral / Chebyshev*
    n_gs, edges_gs = make_grid_star_graph_spec()
    g_gs = eg.Graph.from_edges(n_gs, edges_gs, directed=False, sanitize=True)
    l_sym = eg.laplacian(g_gs, eg.LaplacianKind.SymmetricNormalized)
    lam_pi_def = float(l_sym.estimate_lambda_max())
    lam_pi_exp = float(l_sym.estimate_lambda_max(num_iters=10, safety_factor=1.02, seed=42))
    assert lam_pi_def == lam_pi_exp
    lam_lz_def = float(l_sym.estimate_lambda_max_lanczos())
    lam_lz_exp = float(l_sym.estimate_lambda_max_lanczos(num_steps=16, safety_factor=1.05, seed=42))
    assert lam_lz_def == lam_lz_exp

    e_def = eg.smallest_laplacian_eigenpairs(g_gs, 4)
    e_exp = eg.smallest_laplacian_eigenpairs(
        g_gs, 4, tol=1e-6, max_iterations=500, subspace_dim=None, seed=42, laplacian_shift=2.5
    )
    assert list(e_def[0]) == list(e_exp[0])
    e_cust = eg.smallest_laplacian_eigenpairs(
        g_gs, 4, tol=1e-6, max_iterations=500, subspace_dim=12, seed=42, laplacian_shift=2.0
    )

    koren_def = eg.KorenSpectral(g_gs, dtype=eg.Dtype.Float32).generate().coords(copy=True).ravel()
    koren_exp = eg.KorenSpectral(
        g_gs, tol=1e-6, max_iters=300, seed=42, dtype=eg.Dtype.Float32
    ).generate().coords(copy=True).ravel()
    assert list(koren_def) == list(koren_exp)
    koren_init_def = eg.koren_spectral_init(g_gs, dtype=eg.Dtype.Float32).coords(copy=True).ravel()
    koren_init_exp = eg.koren_spectral_init(
        g_gs, tol=1e-6, max_iterations=300, seed=42, dtype=eg.Dtype.Float32
    ).coords(copy=True).ravel()
    assert list(koren_init_def) == list(koren_init_exp)

    vec_in = np.column_stack([
        np.cos(0.19 * np.arange(n_gs, dtype=np.float64)),
        np.sin(0.31 * np.arange(n_gs, dtype=np.float64)),
    ])
    cheb_heat = eg.chebyshev_heat_spmv_matrix(
        l_sym, vec_in, 0.75, lanczos_steps=12, safety_factor=1.1, seed=42, tail_l1_tol=1e-8, tile_cols=4
    )
    cheb_jl = eg.chebyshev_dog_jl_embedding_matrix(
        l_sym, jl_dim=8, lanczos_steps=12, safety_factor=1.1, seed=42, tail_l1_tol=1e-8, tile_cols=4
    )

    _assert_py_err("py/spec/pi_sf_low", eg.InvalidInputError, bind_call(l_sym.estimate_lambda_max, safety_factor=0.99))
    _assert_py_err("py/spec/lz_sf_low", eg.InvalidInputError, bind_call(l_sym.estimate_lambda_max_lanczos, safety_factor=0.99))
    _assert_py_err("py/spec/safety0", eg.InvalidInputError, bind_call(l_sym.estimate_lambda_max, safety_factor=0.0))
    _assert_py_err("py/spec/shift_neg", eg.InvalidInputError, bind_call(eg.smallest_laplacian_eigenpairs, g_gs, 4, laplacian_shift=-1.0))
    _assert_py_err("py/cheb/tail_neg", eg.InvalidInputError, bind_call(eg.chebyshev_heat_spmv_matrix, l_sym, vec_in, 0.5, tail_l1_tol=-1.0))
    _assert_py_err("py/cheb/tile0", eg.InvalidInputError, bind_call(eg.chebyshev_heat_spmv_matrix, l_sym, vec_in, 0.5, tile_cols=0))

    return {
        "g_csr": {
            "indptr": g_csr.indptr().tolist(), "indices": g_csr.indices().tolist(), "weights": g_csr_w.tolist(),
            "edges": g_csr.edges().ravel().tolist(), "has02": g_csr.has_edge(0, 2),
            "w02": g_csr.edge_weight(0, 2), "conn": g_csr.is_connected(),
        },
        "g_dir": {
            "indptr": g_dir.indptr().tolist(), "indices": g_dir.indices().tolist(), "weights": g_dir_w.tolist(),
            "has20": g_dir.has_edge(2, 0), "has02": g_dir.has_edge(0, 2), "w20": g_dir.edge_weight(2, 0),
        },
        "ml": {"def_eps": def_eps, "dist": ml_dist},
        "oct": {"coul": oct_coul, "maxent": oct_maxent, "kl": oct_kl.ravel(), "ent": oct_ent},
        "kd": {
            "coords": kd_coords.ravel().tolist(), "q": kd_q,
            "kn_idx": kd_kn_idx.tolist(), "kn_d2": kd_kn_d2.tolist(),
            "rad_idx": kd_rad_idx.tolist(), "rad_d2": kd_rad_d2.tolist(),
        },
        "spec": {
            "n_gs": n_gs, "edges_gs": [int(v) for e in edges_gs for v in e],
            "vec_in": [float(v) for v in vec_in.ravel()], "lam_pi": lam_pi_def, "lam_lz": lam_lz_def,
            "e_def": e_def[0], "e_cust_lam": e_cust[0], "e_cust_vec": e_cust[1],
            "koren_def": koren_def, "koren_init_def": koren_init_def, "cheb_heat": cheb_heat, "cheb_jl": cheb_jl,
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

const gCsr = mod.Graph.fromCsr(
  new Uint32Array([0, 2, 3, 5, 5]),
  new Uint32Array([2, 1, 0, 0, 2]),
  new Float32Array([2.5, 1.5, 1.5, 2.5, 3.0]),
  { directed: false, sanitize: true, weightDtype: mod.WeightDtype.Float32 }
);
const gDir = mod.Graph.fromEdgeList(
  4,
  new Uint32Array([2, 0, 0, 1, 1, 2]),
  new Float32Array([1.25, 0.75, 2.5]),
  { directed: true, sanitize: true, weightDtype: mod.WeightDtype.Float32 }
);
expectCode('wasm/graph/empty_indptr', 'InvalidCsr', () => mod.Graph.fromCsr([], []));
expectCode('wasm/graph/nonzero0', 'InvalidCsr', () => mod.Graph.fromCsr([1, 1], []));
expectCode('wasm/graph/nonmono', 'InvalidCsr', () => mod.Graph.fromCsr([0, 2, 1], [1, 0]));
expectCode('wasm/graph/oob_end', 'InvalidCsr', () => mod.Graph.fromCsr([0, 5], [0]));
expectCode('wasm/graph/w_len', 'DimensionMismatch', () => mod.Graph.fromCsr([0, 1, 2], [1, 0], [1.0]));
expectCode('wasm/graph/oob_nbr', 'IndexOutOfBounds', () => mod.Graph.fromCsr([0, 1, 1], [5]));
expectCode('wasm/graph/oob_deg', 'IndexOutOfBounds', () => gCsr.degree(99));
expectCode('wasm/graph/nan_w', 'NonFiniteValue', () => mod.Graph.fromCsr([0, 1, 2], [1, 0], [Number.NaN, 1.0]));
expectCode('wasm/graph/inf_w', 'NonFiniteValue', () => mod.Graph.fromEdgeList(2, [0, 1], [Number.POSITIVE_INFINITY]));
expectCode('wasm/graph/f64_dtype', 'InvalidInput', () => mod.Graph.fromCsr([0, 1, 2], [1, 0], [1, 1], { weightDtype: 'float64' }));

const ml = mod.ManifoldLayout2d.hyperbolicPoincare(3);
const defEps = ml.poincareEps;
const mRec = ml.metric();
assert.equal(mRec.poincareEps, defEps);
ml.setPoint(0, 0.2, 0.1); ml.setPoint(1, -0.15, 0.25); ml.setPoint(2, 0.0, -0.3);
ml.setPoincareEps(5e-4);
assert.equal(ml.metric().poincareEps, ml.poincareEps);
const mlDist = ml.geodesicDistance(0, 1);
for (const bad of [0.0, -0.1, 0.5, 1.0, 1e-50, 0.499999999]) {
  expectCode(`wasm/ml/bad/${bad}`, 'InvalidInput', () => ml.setPoincareEps(bad));
}
for (const nf of [Number.NaN, Number.POSITIVE_INFINITY]) {
  expectCode(`wasm/ml/nf/${nf}`, 'NonFiniteValue', () => ml.setPoincareEps(nf));
}
assert.ok(Math.abs(ml.poincareEps - 5e-4) < 1e-6);

const octPts = new Float32Array([0, 0, 0, 1e-6, 0, 0, 0, 1e-6, 0, 1e-5, 1e-5, 1e-5, 1, 1, 1, -0.5, 0.25, -0.75]);
const oct = new mod.ArenaOctree3d({ maxDepth: 64, coincidentDistSq: 0.0, entropyMinDist: 1e-5, traversalStackCap: 1 });
assert.equal(oct.maxDepth, 64); assert.equal(oct.coincidentDistSq, 0.0); assert.equal(oct.traversalStackCap, 1);
oct.setMaxDepth(48); oct.setMaxDepth(64); oct.setTraversalStackCap(2); oct.setTraversalStackCap(1);
oct.build(octPts);
const octCoul = Array.from(oct.computeCoulombRepulsion(0.5, 1e-6));
const octMaxent = Array.from(oct.computeMaxentRepulsion(0.5, 2.0, 1e-6));
const octKl = Array.from(oct.computeKlRepulsion(0.5));
const octEnt = Array.from(oct.computeEntropyRepulsion(0.5, 0.05));
expectCode('wasm/oct/depth0', 'InvalidInput', () => new mod.ArenaOctree3d({ maxDepth: 0 }));
expectCode('wasm/oct/cap0', 'InvalidInput', () => new mod.ArenaOctree3d({ traversalStackCap: 0 }));
expectCode('wasm/oct/coinc', 'InvalidInput', () => new mod.ArenaOctree3d({ coincidentDistSq: -1 }));
expectCode('wasm/oct/ent', 'InvalidInput', () => new mod.ArenaOctree3d({ entropyMinDist: -1 }));
expectCode('wasm/oct/nan', 'NonFiniteValue', () => new mod.ArenaOctree3d({ coincidentDistSq: Number.NaN }));

const kdNd = mod.LayoutNd.fromCoords(12, 3, new Float32Array(spec.kd_coords));
const kdProxy = new indexMod.DynamicKdTree(kdNd, { leafSize: 3 });
const kd4 = new mod.DynamicKdTree(new Float32Array(spec.kd_coords), 12, 3, { leafSize: 3 });
const kdFromNd = mod.DynamicKdTree.fromLayoutNd(kdNd, { leafSize: 3 });
const kdFromFlat = mod.DynamicKdTree.fromFlat(new Float32Array(spec.kd_coords), 12, 3, { leafSize: 3 });
assert.equal(kdProxy.leafSize, 3); assert.equal(kd4.leafSize, 3);
assert.equal(kdFromNd.leafSize, 3); assert.equal(kdFromFlat.leafSize, 3);
kdProxy.setLeafSize(1);
assert.equal(kdProxy.leafSize, 1);
const kdKn = kdProxy.kNearest(new Float32Array(spec.kd_q), 4);
const kdRad = kdProxy.withinRadius(new Float32Array(spec.kd_q), 1.2);
expectCode('wasm/kd/leaf0', 'InvalidInput', () => new indexMod.DynamicKdTree(kdNd, { leafSize: 0 }));

const gGs = mod.Graph.fromEdgeList(spec.n_gs, new Uint32Array(spec.edges_gs));
const lSym = mod.laplacian(gGs, mod.LaplacianKind.SymmetricNormalized);
const lamPiDef = lSym.estimateLambdaMax();
const lamPiExp = lSym.estimateLambdaMax(10, 1.02, 42);
assert.equal(lamPiDef, lamPiExp);
const lamLzDef = lSym.estimateLambdaMaxLanczos();
const lamLzExp = lSym.estimateLambdaMaxLanczos(16, 1.05, 42);
assert.equal(lamLzDef, lamLzExp);

const eDef = mod.smallestLaplacianEigenpairs(gGs, { nModes: 4 });
const eExp = mod.smallestLaplacianEigenpairs(gGs, { nModes: 4, tol: 1e-6, maxIterations: 500, subspaceDim: null, seed: 42, laplacianShift: 2.5 });
assert.deepEqual(Array.from(eDef.lambdas()), Array.from(eExp.lambdas()));
const eCust = mod.smallestLaplacianEigenpairs(gGs, { nModes: 4, tol: 1e-6, maxIterations: 500, subspaceDim: 12, seed: 42, laplacianShift: 2.0 });

const kDefL = new mod.KorenSpectral().generate(gGs);
const kExpL = new mod.KorenSpectral({ tol: 1e-6, maxIterations: 300, seed: 42 }).generate(gGs);
assert.deepEqual(Array.from(kDefL.copyCoords()), Array.from(kExpL.copyCoords()));
const kInitDef = mod.korenSpectralInit(gGs);
const kInitExp = mod.korenSpectralInit(gGs, { tol: 1e-6, maxIterations: 300, seed: 42 });
assert.deepEqual(Array.from(kInitDef.copyCoords()), Array.from(kInitExp.copyCoords()));

const chebHeat = Array.from(mod.chebyshevHeatSpmvMatrix(lSym, new Float64Array(spec.vec_in), 2, 0.75, { lanczosSteps: 12, safetyFactor: 1.1, seed: 42, tailL1Tol: 1e-8, tileCols: 4 }));
const chebJl = Array.from(mod.chebyshevDogJlEmbeddingMatrix(lSym, { jlDim: 8, lanczosSteps: 12, safetyFactor: 1.1, seed: 42, tailL1Tol: 1e-8, tileCols: 4 }));

expectCode('wasm/spec/pi_sf_low', 'InvalidInput', () => lSym.estimateLambdaMax(10, 0.99, 42));
expectCode('wasm/spec/lz_sf_low', 'InvalidInput', () => lSym.estimateLambdaMaxLanczos(16, 0.99, 42));
expectCode('wasm/spec/sf0', 'InvalidInput', () => lSym.estimateLambdaMax(10, 0.0, 42));
expectCode('wasm/spec/shift', 'InvalidInput', () => mod.smallestLaplacianEigenpairs(gGs, { nModes: 4, laplacianShift: -1.0 }));
expectCode('wasm/cheb/tail', 'InvalidInput', () => mod.chebyshevHeatSpmvMatrix(lSym, new Float64Array(spec.vec_in), 2, 0.5, { tailL1Tol: -1.0 }));
expectCode('wasm/cheb/tile0', 'InvalidInput', () => mod.chebyshevHeatSpmvMatrix(lSym, new Float64Array(spec.vec_in), 2, 0.5, { tileCols: 0 }));

const out = {
  gCsr: { indptr: Array.from(gCsr.indptr()), indices: Array.from(gCsr.indices()), weights: Array.from(gCsr.weights()), edges: Array.from(gCsr.edges()), has02: gCsr.hasEdge(0, 2), w02: gCsr.edgeWeight(0, 2), conn: gCsr.isConnected() },
  gDir: { indptr: Array.from(gDir.indptr()), indices: Array.from(gDir.indices()), weights: Array.from(gDir.weights()), has20: gDir.hasEdge(2, 0), has02: gDir.hasEdge(0, 2), w20: gDir.edgeWeight(2, 0) },
  ml: { defEps, dist: mlDist },
  oct: { coul: octCoul, maxent: octMaxent, kl: octKl, ent: octEnt },
  kd: { knIdx: kdKn.map((x) => x.index), knD2: kdKn.map((x) => x.distSq), radIdx: kdRad.map((x) => x.index), radD2: kdRad.map((x) => x.distSq) },
  spec: {
    lamPi: lamPiDef, lamLz: lamLzDef, eDef: Array.from(eDef.lambdas()),
    eCustLam: Array.from(eCust.lambdas()), eCustVec: Array.from(eCust.vectors()),
    korenDef: Array.from(kDefL.copyCoords()), korenInitDef: Array.from(kInitDef.copyCoords()),
    chebHeat, chebJl,
  },
};
kInitExp.free?.(); kInitDef.free?.(); kExpL.free?.(); kDefL.free?.();
eCust.free?.(); eExp.free?.(); eDef.free?.(); lSym.free?.(); gGs.free?.();
kdFromFlat.free?.(); kdFromNd.free?.(); kd4.free?.(); kdProxy.free?.(); kdNd.free?.();
oct.free?.(); ml.free?.(); gDir.free?.(); gCsr.free?.();
console.log(JSON.stringify(out));
"""


def run_cross_target_graph_manifold_trees_spectral_parity(
    eg: Any, wasm_pkg: pathlib.Path
) -> list[dict[str, Any]]:
    """Verify Python <-> WASM parity for Graph CSR/errors, ManifoldLayout2d, ArenaOctree3d, DynamicKdTree, and spectral options."""
    if not hasattr(eg, "ArenaOctree3d") or not hasattr(eg, "DynamicKdTree"):
        return []
    if resolve_wasm_entries(wasm_pkg) is None:
        return []

    t0 = time.perf_counter()
    py = _run_py_checks(eg)
    spec = {
        "kd_coords": py["kd"]["coords"],
        "kd_q": py["kd"]["q"],
        "n_gs": py["spec"]["n_gs"],
        "edges_gs": py["spec"]["edges_gs"],
        "vec_in": py["spec"]["vec_in"],
    }
    ws = run_node_json(wasm_pkg, _NODE_SCRIPT, spec)

    max_diff = 0.0
    assert py["g_csr"]["indptr"] == ws["gCsr"]["indptr"]
    assert py["g_csr"]["indices"] == ws["gCsr"]["indices"]
    assert py["g_csr"]["edges"] == ws["gCsr"]["edges"]
    assert py["g_csr"]["has02"] is ws["gCsr"]["has02"] is True
    assert py["g_csr"]["conn"] is ws["gCsr"]["conn"] is False
    max_diff = max(max_diff, check_array_close("graph/csr_w", py["g_csr"]["weights"], ws["gCsr"]["weights"], 1e-5))
    max_diff = max(max_diff, check_array_close("graph/w02", [py["g_csr"]["w02"]], [ws["gCsr"]["w02"]], 1e-5))
    assert py["g_dir"]["indptr"] == ws["gDir"]["indptr"] and py["g_dir"]["indices"] == ws["gDir"]["indices"]
    assert py["g_dir"]["has20"] is ws["gDir"]["has20"] is True and py["g_dir"]["has02"] is ws["gDir"]["has02"] is False
    max_diff = max(max_diff, check_array_close("graph/dir_w", py["g_dir"]["weights"], ws["gDir"]["weights"], 1e-5))

    max_diff = max(max_diff, check_array_close("manifold/def_eps", [py["ml"]["def_eps"]], [ws["ml"]["defEps"]], 1e-7))
    max_diff = max(max_diff, check_array_close("manifold/dist", [py["ml"]["dist"]], [ws["ml"]["dist"]], 1e-5))

    for key in ("coul", "maxent", "kl", "ent"):
        max_diff = max(max_diff, check_array_close(f"octree/{key}", py["oct"][key], ws["oct"][key], 1e-4))

    assert py["kd"]["kn_idx"] == ws["kd"]["knIdx"]
    max_diff = max(max_diff, check_array_close("kdtree/kn_d2", py["kd"]["kn_d2"], ws["kd"]["knD2"], 1e-5))
    assert set(py["kd"]["rad_idx"]) == set(ws["kd"]["radIdx"])
    py_rad_map = dict(zip(py["kd"]["rad_idx"], py["kd"]["rad_d2"]))
    ws_rad_map = dict(zip(ws["kd"]["radIdx"], ws["kd"]["radD2"]))
    for idx, py_d2 in py_rad_map.items():
        max_diff = max(max_diff, check_array_close(f"kdtree/rad/{idx}", [py_d2], [ws_rad_map[idx]], 1e-5))

    sp = py["spec"]
    wsp = ws["spec"]
    max_diff = max(max_diff, check_array_close("spec/lam_pi", [sp["lam_pi"]], [wsp["lamPi"]], 1e-12))
    max_diff = max(max_diff, check_array_close("spec/lam_lz", [sp["lam_lz"]], [wsp["lamLz"]], 1e-12))
    max_diff = max(max_diff, check_array_close("spec/e_def", sp["e_def"], wsp["eDef"], 1e-10))
    max_diff = max(max_diff, check_array_close("spec/e_cust_lam", sp["e_cust_lam"], wsp["eCustLam"], 1e-10))
    max_diff = max(max_diff, check_array_close("spec/e_cust_vec", sp["e_cust_vec"], wsp["eCustVec"], 1e-10))
    max_diff = max(max_diff, check_array_close("spec/koren_def", sp["koren_def"], wsp["korenDef"], 1e-5))
    max_diff = max(max_diff, check_array_close("spec/koren_init_def", sp["koren_init_def"], wsp["korenInitDef"], 1e-5))
    max_diff = max(max_diff, check_array_close("cheb/heat", sp["cheb_heat"], wsp["chebHeat"], 1e-12))
    max_diff = max(max_diff, check_array_close("cheb/jl", sp["cheb_jl"], wsp["chebJl"], 1e-12))

    return [{
        "case": "cross_target_graph_manifold_trees_spectral_py_vs_wasm",
        "status": "pass",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "max_diff": round(max_diff, 12),
    }]
