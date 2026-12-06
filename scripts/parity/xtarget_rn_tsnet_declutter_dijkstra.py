"""Cross-target Python <-> WASM parity for RN-tsNET, TwinDeclutterer, Dijkstra, datasets, and Graph helpers."""

from __future__ import annotations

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


def run_cross_target_rn_tsnet_declutter_dijkstra_parity(
    eg: Any, wasm_pkg: Any
) -> list[dict[str, Any]]:
    """Verify Python <-> WASM parity for TsNet Auto/stages/RW, TwinDeclutterer, Dijkstra, datasets, and helpers."""
    import numpy as np

    if not hasattr(eg, "TwinDeclutterer") or not hasattr(eg, "dijkstra_single_source"):
        return []
    if resolve_wasm_entries(wasm_pkg) is None:
        return []

    t0 = time.perf_counter()

    # 1. TsNet Auto (N <= 256 -> exact vs N > 256 -> linear_fft), stages, TwoStepRandomWalk + max_bridge_degree
    g16_edges = make_grid_edges(4, 4)
    g16 = eg.Graph.from_edges(16, g16_edges, directed=False, sanitize=True)
    g260_edges = make_grid_edges(13, 20)
    g260 = eg.Graph.from_edges(260, g260_edges, directed=False, sanitize=True)
    init16_f32 = np.array(make_asymmetric_coords(16, scale=0.6), dtype=np.float32)
    init260_f32 = np.array(make_asymmetric_coords(260, scale=0.6), dtype=np.float32)

    ts_auto_small = eg.TsNetSolver.pure_2hop(
        g16, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32
    )
    assert ts_auto_small.resolved_backend == eg.TsNetBackend.Exact
    l_auto_sm = eg.Layout2d.from_coords(init16_f32)
    ts_auto_small.run(l_auto_sm)
    assert ts_auto_small.total_fft_2d_calls == 0

    ts_auto_big = eg.TsNetSolver.pure_2hop(
        g260, backend=eg.TsNetBackend.LinearFft, stage_iterations=(1, 1, 1),
        learning_rate=eg.tsnet_linear_lr(260, divisor=3.0), seed=42, dtype=eg.Dtype.Float32,
    )
    assert ts_auto_big.resolved_backend == eg.TsNetBackend.LinearFft
    l_auto_bg = eg.Layout2d.from_coords(init260_f32)
    ts_auto_big.run(l_auto_bg)
    assert ts_auto_big.total_fft_2d_calls > 0

    # TsNetStage + from_probabilities_with_stages + SparseProbabilities.from_csr
    probs_rw = eg.graph_12hop_row_normalized_probabilities(
        g16, w2=0.4, max_2hop_per_node=8, degree_beta=0.25, mode=eg.TwoHopSamplingMode.TwoStepRandomWalk, max_bridge_degree=3, seed=42
    )
    probs_csr = eg.SparseProbabilities.from_csr(16, probs_rw.indptr(), probs_rw.indices(), probs_rw.values())
    assert list(probs_csr.indptr()) == list(probs_rw.indptr())
    stages_py = [
        eg.TsNetStage(2, exaggeration=4.0, lambda_kl=1.0, lambda_c=0.1, lambda_r=0.0, momentum=0.5),
        eg.TsNetStage(2, exaggeration=1.0, lambda_kl=1.0, lambda_c=0.0, lambda_r=0.0, momentum=0.8),
    ]
    l_st_py = eg.Layout2d.from_coords(init16_f32)
    ts_st_py = eg.TsNetSolver.from_probabilities_with_stages(probs_csr, stages_py, backend=eg.TsNetBackend.Exact, learning_rate=eg.tsnet_linear_lr(16, divisor=3.0), seed=42, dtype=eg.Dtype.Float32)
    ts_st_py.run(l_st_py)

    pairs_rw = eg.extract_sparse_1hop_2hop_pairs(g16, max_2hop_per_node=8, mode=eg.TwoHopSamplingMode.TwoStepRandomWalk, max_bridge_degree=3, seed=42)
    l_rn_rw = eg.Layout2d.from_coords(init16_f32)
    ts_rn_rw = eg.TsNetSolver.from_graph_row_normalized(
        g16, w2=0.4, max_2hop_per_node=8, degree_beta=0.25, mode=eg.TwoHopSamplingMode.TwoStepRandomWalk, max_bridge_degree=3,
        backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32,
    )
    ts_rn_rw.run(l_rn_rw)

    # __new__ constructors (SgdSolver, TsNetSolver, GuMapSolver) & TsNet stage_iterations
    knn16 = eg.build_pure_2hop_knn(g16).knn
    perps16 = eg.compute_nodewise_2hop_perplexities(g16)
    probs16 = eg.compute_knn_probabilities(knn16, perps16)

    l_sgd_new = eg.Layout2d.from_coords(init16_f32)
    s_sgd_new = eg.SgdSolver(g16, dtype=eg.Dtype.Float32)
    assert s_sgd_new.total_iterations == 60
    s_sgd_new.run(l_sgd_new)

    gumap_init16_f32 = (init16_f32 * 5.0).astype(np.float32)
    l_gm_new = eg.Layout2d.from_coords(gumap_init16_f32)
    l_gm_dog = eg.Layout2d.from_coords(gumap_init16_f32)
    s_gm_new = eg.GuMapSolver(g16, dtype=eg.Dtype.Float32)
    eg.GuMapSolver.from_graph_dog(g16, dtype=eg.Dtype.Float32).step(l_gm_dog)
    s_gm_new.step(l_gm_new)
    assert np.array_equal(l_gm_new.coords(copy=True), l_gm_dog.coords(copy=True))
    l_gm_lr = eg.Layout2d.from_coords(gumap_init16_f32)
    eg.GuMapSolver(g16, learning_rate=0.2, dtype=eg.Dtype.Float32).step(l_gm_lr)

    si_ctors: dict[str, Any] = {
        "new": eg.TsNetSolver(g16, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 3, 2), dtype=eg.Dtype.Float32),
        "pure": eg.TsNetSolver.pure_2hop(g16, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 3, 2), dtype=eg.Dtype.Float32),
        "knn": eg.TsNetSolver.from_knn(knn16, perps16, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 3, 2), dtype=eg.Dtype.Float32),
        "probs": eg.TsNetSolver.from_probabilities(probs16, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 3, 2), dtype=eg.Dtype.Float32),
        "bfs": eg.TsNetSolver.from_graph_partial_bfs(g16, k=15, uniform_perplexity=15.0, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 3, 2), dtype=eg.Dtype.Float32),
        "rn": eg.TsNetSolver.from_graph_row_normalized(g16, w2=0.35, max_2hop_per_node=32, mode=eg.TwoHopSamplingMode.DegreeOrderedHubSuppressed, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 3, 2), dtype=eg.Dtype.Float32),
    }
    si_coords_py: dict[str, Any] = {}
    for k_si, sv_si in si_ctors.items():
        assert sv_si.total_iterations == 7
        lay_si = eg.Layout2d.from_coords(init16_f32)
        sv_si.run(lay_si)
        si_coords_py[k_si] = lay_si.coords(copy=True).ravel()

    assert_non_panic_error("py/tsnet/bad_stage_iterations_len", lambda: eg.TsNetSolver(g16, stage_iterations=(2, 2)))
    assert_non_panic_error("py/tsnet/bad_stage_iterations_zero", lambda: eg.TsNetSolver(g16, stage_iterations=(0, 2, 2)))
    assert_non_panic_error("py/tsnet/bad_stage_iterations_bool", lambda: eg.TsNetSolver(g16, stage_iterations=(True, 2, 2)))

    # 1b. Canonical presets (rn_tsnet, graph_tsne, l_tsnet), current_effective_lr, warmup & max_step_norm
    sv_rn_p = eg.TsNetSolver.rn_tsnet(g16, backend=eg.TsNetBackend.Exact, stage_iterations=(4, 4, 4), seed=42, dtype=eg.Dtype.Float32)
    lr0_py = float(sv_rn_p.current_effective_lr)
    l_rn_p = eg.Layout2d.from_coords(init16_f32)
    sv_rn_p.step(l_rn_p)
    lr1_py = float(sv_rn_p.current_effective_lr)
    assert lr0_py > 0.0 and abs(lr1_py - 2.0 * lr0_py) < 1e-12
    sv_rn_p.run(l_rn_p)
    assert sv_rn_p.current_effective_lr == 0.0

    sv_rn_ovr = eg.TsNetSolver.rn_tsnet(g16, backend=eg.TsNetBackend.Exact, stage_iterations=(4, 4, 4), lr_warmup_steps=4, max_step_norm=0.5, w2=0.35, max_2hop_per_node=8, seed=42, dtype=eg.Dtype.Float32)
    l_rn_ovr = eg.Layout2d.from_coords(init16_f32); sv_rn_ovr.run(l_rn_ovr)
    sv_rn_unc = eg.TsNetSolver.rn_tsnet(g16, backend=eg.TsNetBackend.Exact, stage_iterations=(4, 4, 4), max_2hop_per_node=None, seed=42, dtype=eg.Dtype.Float32)
    l_rn_unc = eg.Layout2d.from_coords(init16_f32); sv_rn_unc.run(l_rn_unc)
    l_k16, l_p16 = eg.l_tsnet_knn_params(16)
    sv_rn_bal = eg.TsNetSolver.rn_tsnet_balanced(g16, backend=eg.TsNetBackend.Exact, stage_iterations=(4, 4, 4, 4), seed=42, dtype=eg.Dtype.Float32)
    l_rn_bal = eg.Layout2d.from_coords(init16_f32); sv_rn_bal.run(l_rn_bal)
    sv_rn_drng = eg.TsNetSolver.rn_tsnet_drng(g16, backend=eg.TsNetBackend.Exact, stage_iterations=(4, 4, 4), seed=42, dtype=eg.Dtype.Float32)
    l_rn_drng = eg.Layout2d.from_coords(init16_f32); sv_rn_drng.run(l_rn_drng)
    sv_gts_p = eg.TsNetSolver.graph_tsne(g16, backend=eg.TsNetBackend.Exact, stage_iterations=(4, 4, 4), seed=42, dtype=eg.Dtype.Float32)
    l_gts_p = eg.Layout2d.from_coords(init16_f32); sv_gts_p.run(l_gts_p)
    sv_lts_p = eg.TsNetSolver.l_tsnet(g16, k=l_k16, uniform_perplexity=l_p16, backend=eg.TsNetBackend.Exact, seed=42, dtype=eg.Dtype.Float32)
    assert sv_lts_p.total_iterations == 500
    l_lts_p = eg.Layout2d.from_coords(init16_f32); sv_lts_p.run_steps(l_lts_p, 4)
    lts_lr_py = float(sv_lts_p.current_effective_lr)
    sv_lts_p.run_steps(l_lts_p, 256)
    assert sv_lts_p.stage_index == 1
    sv_lts_s2 = eg.TsNetSolver.l_tsnet(g16, k=l_k16, uniform_perplexity=l_p16, backend=eg.TsNetBackend.Exact, stage_iterations=(4, 4), lambda_r_stage2=0.4, seed=42, dtype=eg.Dtype.Float32)
    l_lts_s2 = eg.Layout2d.from_coords(init16_f32); sv_lts_s2.run(l_lts_s2)
    sv_lts_ex = eg.TsNetSolver.l_tsnet(g16, k=l_k16, uniform_perplexity=l_p16, backend=eg.TsNetBackend.Exact, exaggeration=2.0, seed=42, dtype=eg.Dtype.Float32)
    assert sv_lts_ex.total_iterations == 500
    l_lts_ex = eg.Layout2d.from_coords(init16_f32); sv_lts_ex.run(l_lts_ex)
    assert sv_lts_ex.stage_index == 1
    assert_non_panic_error("py/l_tsnet/bad_si3", lambda: eg.TsNetSolver.l_tsnet(g16, k=l_k16, uniform_perplexity=l_p16, stage_iterations=(4, 4, 4)))

    # 1c. Preset parity on >256 2-hop neighbors (star+ring 301), rn_tsnet_fast, stage_two_hop_caps, and max_step_norm=None override
    hub300_edges = [(0, v) for v in range(1, 301)] + [(v, (v % 300) + 1) for v in range(1, 301)]
    g_hub300 = eg.Graph.from_edges(301, hub300_edges, directed=False, sanitize=True)
    init301_f32 = np.array(make_asymmetric_coords(301, scale=0.6), dtype=np.float32)
    l_hub_def_py = eg.Layout2d.from_coords(init301_f32)
    l_hub_256_py = eg.Layout2d.from_coords(init301_f32)
    l_hub_32_py = eg.Layout2d.from_coords(init301_f32)
    l_hub_rn_def_py = eg.Layout2d.from_coords(init301_f32)
    l_hub_rn_256_py = eg.Layout2d.from_coords(init301_f32)
    l_hub_rn_32_py = eg.Layout2d.from_coords(init301_f32)
    l_hub_fast_py = eg.Layout2d.from_coords(init301_f32)
    eg.TsNetSolver.rn_tsnet(g_hub300, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_hub_def_py)
    eg.TsNetSolver.rn_tsnet(g_hub300, max_2hop_per_node=256, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_hub_256_py)
    eg.TsNetSolver.rn_tsnet(g_hub300, max_2hop_per_node=32, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_hub_32_py)
    eg.TsNetSolver.from_graph_row_normalized(g_hub300, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_hub_rn_def_py)
    eg.TsNetSolver.from_graph_row_normalized(g_hub300, max_2hop_per_node=256, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_hub_rn_256_py)
    eg.TsNetSolver.from_graph_row_normalized(g_hub300, max_2hop_per_node=32, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_hub_rn_32_py)
    sv_fast_py = eg.TsNetSolver.rn_tsnet_fast(g_hub300, backend=eg.TsNetBackend.Exact, stage_iterations=(2, 2, 2), stage_two_hop_caps=(16, 16, 256), seed=42, dtype=eg.Dtype.Float32)
    assert sv_fast_py.total_iterations == 6
    assert sv_fast_py.probabilities_csr() is None
    assert sv_fast_py.to_sparse_probabilities().nnz == sv_fast_py.num_edges == 2 * sv_fast_py.num_undirected_edges
    assert sv_fast_py.to_stage_sparse_probabilities(0).nnz < sv_fast_py.num_edges
    assert sv_lts_s2.probabilities_csr() is not None
    sv_fast_py.run(l_hub_fast_py)
    assert np.array_equal(l_hub_def_py.coords(copy=True), l_hub_256_py.coords(copy=True))
    assert not np.allclose(l_hub_def_py.coords(copy=True), l_hub_32_py.coords(copy=True))
    assert np.array_equal(l_hub_rn_def_py.coords(copy=True), l_hub_rn_256_py.coords(copy=True))
    assert not np.allclose(l_hub_rn_def_py.coords(copy=True), l_hub_rn_32_py.coords(copy=True))

    star200_edges = [(0, v) for v in range(1, 200)]
    g_star200 = eg.Graph.from_edges(200, star200_edges, directed=False, sanitize=True)
    init200_f32 = (np.array(make_asymmetric_coords(200, scale=1.0), dtype=np.float32) * 16.0).astype(np.float32)
    l_rn_nocap_py = eg.Layout2d.from_coords(init200_f32)
    l_rn_cap_py = eg.Layout2d.from_coords(init200_f32)
    l_gt_nocap_py = eg.Layout2d.from_coords(init200_f32)
    l_gt_cap_py = eg.Layout2d.from_coords(init200_f32)
    eg.TsNetSolver.rn_tsnet(g_star200, backend=eg.TsNetBackend.Exact, max_step_norm=None, stage_iterations=(30, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_rn_nocap_py)
    eg.TsNetSolver.rn_tsnet(g_star200, backend=eg.TsNetBackend.Exact, stage_iterations=(30, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_rn_cap_py)
    eg.TsNetSolver.graph_tsne(g_star200, backend=eg.TsNetBackend.Exact, max_step_norm=None, stage_iterations=(30, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_gt_nocap_py)
    eg.TsNetSolver.graph_tsne(g_star200, backend=eg.TsNetBackend.Exact, stage_iterations=(30, 2, 2), seed=42, dtype=eg.Dtype.Float32).run(l_gt_cap_py)
    assert not np.allclose(l_rn_nocap_py.coords(copy=True), l_rn_cap_py.coords(copy=True))
    assert not np.allclose(l_gt_nocap_py.coords(copy=True), l_gt_cap_py.coords(copy=True))

    # 2. TwinDeclutterer / declutter_twins_2d (f32/f64 + degenerate cases)
    twin_coords_f32 = np.array(
        [[0.0, 0.0], [0.0, 0.0], [1e-7, -1e-7], [1.0, 0.0], [2.0, 1.0], [0.0, 2.0]],
        dtype=np.float32,
    )
    td_1 = eg.TwinDeclutterer(iterations=1, dtype=eg.Dtype.Float32)
    l_td_1 = eg.Layout2d.from_coords(twin_coords_f32)
    td_1.apply(l_td_1)
    assert td_1.last_moved_count >= 2 and td_1.last_cluster_count >= 1
    td_r = eg.TwinDeclutterer(iterations=4, dtype=eg.Dtype.Float32)
    td_s = eg.TwinDeclutterer(iterations=4, dtype=eg.Dtype.Float32)
    l_td_r = eg.Layout2d.from_coords(twin_coords_f32)
    l_td_s = eg.Layout2d.from_coords(twin_coords_f32)
    td_r.apply(l_td_r)
    td_s.apply(l_td_s)
    assert td_r.last_cluster_count >= 1
    assert np.array_equal(l_td_r.coords(copy=True), l_td_s.coords(copy=True))
    l_td_64 = eg.Layout2d.from_coords(twin_coords_f32.astype(np.float64))
    passes_64 = eg.declutter_twins_2d(l_td_64, iterations=4)
    l_td_32 = eg.Layout2d.from_coords(twin_coords_f32)
    passes_32 = eg.declutter_twins_2d(l_td_32, iterations=4)
    assert passes_64 == passes_32 >= 1
    assert np.max(np.abs(l_td_64.coords(copy=True) - l_td_r.coords(copy=True))) < 1e-4

    # Degenerate twin cases: n <= 1 and collapsed diag <= 1e-12
    deg_out_py: list[Any] = []
    for deg_c in (np.zeros((0, 2), dtype=np.float32), np.array([[1.0, 2.0]], dtype=np.float32), np.zeros((4, 2), dtype=np.float32)):
        l_d = eg.Layout2d.from_coords(deg_c)
        assert eg.declutter_twins_2d(l_d) >= 0 and l_d.is_all_finite()
        deg_out_py.append(l_d.coords(copy=True).ravel())
    assert np.array_equal(deg_out_py[1], np.array([1.0, 2.0], dtype=np.float32))

    # 3. transitive_reduction
    dag5 = eg.Graph.from_edges(5, [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3), (3, 4)], directed=True, sanitize=True)
    tr5 = eg.transitive_reduction(dag5)
    assert tr5.num_edges == 4

    # 4. DijkstraWorkspace / dijkstra_single_source / all_pairs_dijkstra (weighted + disconnected)
    w6_edges = [(0, 1), (1, 2), (0, 2), (2, 3), (4, 5)]
    w6_weights = [1.0, 1.5, 4.0, 2.0, 0.7]
    g6_w = eg.Graph.from_edges(6, w6_edges, weights=w6_weights, directed=False, sanitize=True, weight_dtype=eg.Dtype.Float32)
    dws = eg.DijkstraWorkspace(6)
    d_ws0 = dws.dijkstra_from(g6_w, 0)
    d_ss0 = eg.dijkstra_single_source(g6_w, 0)
    d_apsp = eg.all_pairs_dijkstra(g6_w)
    assert np.isinf(d_ss0[4]) and np.array_equal(d_ws0, d_ss0)

    # 5. adjusted_patch_nig_detail & LayoutDegeneracy ratios
    l_nig = eg.Layout2d.from_coords(init16_f32)
    nig_det_py = eg.adjusted_patch_nig_detail(l_nig, [0] * 8 + [1] * 8, patch_radius=16, canvas_size=1024, pad_frac=0.05, seed=42)
    l_deg = eg.Layout2d.from_coords(twin_coords_f32)
    deg6_py = eg.layout_degeneracy(eg.Graph.from_edges(6, [(0, 1), (1, 2)], directed=False, sanitize=True), l_deg)

    # 6. Datasets & synthetic generators + Graph helpers
    ds_names = eg.list_datasets()
    cat = eg.dataset_catalog()
    ds_first = eg.dataset_info(ds_names[0])
    assert len(cat) == len(ds_names) >= 1 and ds_first.name == ds_names[0]
    gw = eg.generate_weighted_graph(12, avg_degree=4, min_weight=0.2, max_weight=1.5, seed=42)
    gdag = eg.generate_layered_dag(3, 4, edge_prob=0.4, seed=42)
    gsbm, sbm_lbl = eg.generate_sbm_graph([5, 5], p_intra=0.6, p_inter=0.1, seed=42)
    gtor = eg.generate_torus_grid(3, 4, triangulated=True)
    gico = eg.generate_spherical_icosphere(1)
    gsph = eg.generate_spherical_grid(4, 6)
    ghyp = eg.generate_hyperbolic_tree(branching_factor=2, depth=3)

    assert len(g6_w) == 6 and g6_w.has_edge(0, 1) and not g6_w.has_edge(0, 4)
    assert g6_w.edge_weight(0, 4) is None and abs(float(g6_w.edge_weight(0, 1) or 0.0) - 1.0) < 1e-6
    assert not g6_w.is_connected() and g16.is_connected() and g6_w.weight_dtype == eg.Dtype.Float32

    assert_non_panic_error("py/dijkstra/oob", lambda: eg.dijkstra_single_source(g6_w, 99))

    spec_payload = {
        "g16_edges": [int(v) for e in g16_edges for v in e],
        "g260_edges": [int(v) for e in g260_edges for v in e],
        "init16": [float(v) for v in init16_f32.ravel()],
        "init260": [float(v) for v in init260_f32.ravel()],
        "twin_coords": [float(v) for v in twin_coords_f32.ravel()],
        "w6_edges": [int(v) for e in w6_edges for v in e],
        "w6_weights": w6_weights,
        "hub300_edges": [int(v) for e in hub300_edges for v in e],
        "init301": [float(v) for v in init301_f32.ravel()],
        "star200_edges": [int(v) for e in star200_edges for v in e],
        "init200": [float(v) for v in init200_f32.ravel()],
    }

    node_body = """
const g16 = mod.Graph.fromEdgeList(16, new Uint32Array(spec.g16_edges));
const g260 = mod.Graph.fromEdgeList(260, new Uint32Array(spec.g260_edges));
const init16 = new Float32Array(spec.init16);
const init260 = new Float32Array(spec.init260);

const tsSm = mod.TsNetSolver.pure2Hop(g16, { backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42 });
assert.equal(tsSm.resolvedBackend, mod.TsNetBackend.Exact);
const lSm = mod.Layout2d.fromCoords(init16);
tsSm.run(lSm);
assert.equal(tsSm.totalFft2dCalls, 0);

const tsBg = mod.TsNetSolver.pure2Hop(g260, { backend: mod.TsNetBackend.LinearFft, stageIterations: [1, 1, 1], learningRate: mod.tsnetLinearLr(260, 3.0), seed: 42 });
assert.equal(tsBg.resolvedBackend, mod.TsNetBackend.LinearFft);
const lBg = mod.Layout2d.fromCoords(init260);
tsBg.run(lBg);
assert.ok(tsBg.totalFft2dCalls > 0);

const probsRw = mod.graph12hopRowNormalizedProbabilitiesWithOptions(g16, { w2: 0.4, max2hopPerNode: 8, degreeBeta: 0.25, mode: mod.TwoHopSamplingMode.TwoStepRandomWalk, maxBridgeDegree: 3, seed: 42 });
const probsCsr = mod.SparseProbabilities.fromCsr(16, probsRw.indptr(), probsRw.indices(), probsRw.values());
const stages = [
  new mod.TsNetStage(2, { exaggeration: 4.0, lambdaKl: 1.0, lambdaC: 0.1, lambdaR: 0.0, momentum: 0.5 }),
  new mod.TsNetStage(2, { exaggeration: 1.0, lambdaKl: 1.0, lambdaC: 0.0, lambdaR: 0.0, momentum: 0.8 }),
];
const tsSt = mod.TsNetSolver.fromProbabilitiesWithStages(probsCsr, stages, { backend: mod.TsNetBackend.Exact, learningRate: mod.tsnetLinearLr(16, 3.0), seed: 42 });
const lSt = mod.Layout2d.fromCoords(init16);
tsSt.run(lSt);

const pairsRw = mod.extractSparse1hop2hopPairsWithMode(g16, { max2hopPerNode: 8, mode: mod.TwoHopSamplingMode.TwoStepRandomWalk, maxBridgeDegree: 3, seed: 42 });
const tsRnRw = mod.TsNetSolver.fromGraphRowNormalized(g16, {
  w2: 0.4, max2hopPerNode: 8, degreeBeta: 0.25, mode: mod.TwoHopSamplingMode.TwoStepRandomWalk, maxBridgeDegree: 3,
  backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42,
});
const lRnRw = mod.Layout2d.fromCoords(init16);
tsRnRw.run(lRnRw);

const sgdNew = new mod.SgdSolver(g16);
assert.equal(sgdNew.totalIterations, 60);
const lSgdNew = mod.Layout2d.fromCoords(init16);
sgdNew.run(lSgdNew);

const gumapInit16 = new Float32Array(spec.init16.map((v) => v * 5.0));
const gmNew = new mod.GuMapSolver(g16);
const lGmNew = mod.Layout2d.fromCoords(gumapInit16);
const lGmDog = mod.Layout2d.fromCoords(gumapInit16);
gmNew.step(lGmNew);
mod.GuMapSolver.fromGraphDog(g16).step(lGmDog);
assert.deepEqual(Array.from(lGmNew.coordsView()), Array.from(lGmDog.coordsView()));
const lGmLr = mod.Layout2d.fromCoords(gumapInit16);
new mod.GuMapSolver(g16, { learningRate: 0.2 }).step(lGmLr);

const pureRes16 = mod.buildPure2hopKnn(g16);
const knn16 = pureRes16.knn();
const perps16 = mod.computeNodewise2hopPerplexities(g16);
const probs16 = mod.computeKnnProbabilities(knn16, perps16);
const siOpts = { backend: mod.TsNetBackend.Exact, stageIterations: [2, 3, 2] };
const siSolvers = {
  new: new mod.TsNetSolver(g16, siOpts),
  pure: mod.TsNetSolver.pure2Hop(g16, siOpts),
  knn: mod.TsNetSolver.fromKnn(knn16, { perplexities: Array.from(perps16), uniformPerplexity: 15.0, ...siOpts }),
  probs: mod.TsNetSolver.fromProbabilities(probs16, siOpts),
  bfs: mod.TsNetSolver.fromGraphPartialBfs(g16, { k: 15, uniformPerplexity: 15.0, ...siOpts }),
  rn: mod.TsNetSolver.fromGraphRowNormalized(g16, { w2: 0.35, max2hopPerNode: 32, mode: mod.TwoHopSamplingMode.DegreeOrderedHubSuppressed, ...siOpts }),
};
const siCoords = {};
for (const [kSi, svSi] of Object.entries(siSolvers)) {
  assert.equal(svSi.totalIterations, 7);
  const lSi = mod.Layout2d.fromCoords(init16);
  svSi.run(lSi);
  siCoords[kSi] = Array.from(lSi.coordsView());
  lSi.free?.();
  svSi.free?.();
}
probs16.free?.(); knn16.free?.(); pureRes16.free?.();

const svRnP = mod.TsNetSolver.rnTsnet(g16, { backend: mod.TsNetBackend.Exact, stageIterations: [4, 4, 4], seed: 42 });
const lr0 = svRnP.currentEffectiveLr;
const lRnP = mod.Layout2d.fromCoords(init16);
svRnP.step(lRnP);
const lr1 = svRnP.currentEffectiveLr;
svRnP.run(lRnP);
assert.equal(svRnP.currentEffectiveLr, 0.0);

const svRnOvr = mod.TsNetSolver.rnTsnet(g16, { backend: mod.TsNetBackend.Exact, stageIterations: [4, 4, 4], lrWarmupSteps: 4, maxStepNorm: 0.5, w2: 0.35, max2hopPerNode: 8, seed: 42 });
const lRnOvr = mod.Layout2d.fromCoords(init16); svRnOvr.run(lRnOvr);
const svRnUnc = mod.TsNetSolver.rnTsnet(g16, { backend: mod.TsNetBackend.Exact, stageIterations: [4, 4, 4], max2hopPerNode: null, seed: 42 });
const lRnUnc = mod.Layout2d.fromCoords(init16); svRnUnc.run(lRnUnc);
const svRnBal = mod.TsNetSolver.rnTsnetBalanced(g16, { backend: mod.TsNetBackend.Exact, stageIterations: [4, 4, 4, 4], seed: 42 });
const lRnBal = mod.Layout2d.fromCoords(init16); svRnBal.run(lRnBal);
const svRnDrng = mod.TsNetSolver.rnTsnetDrng(g16, { backend: mod.TsNetBackend.Exact, stageIterations: [4, 4, 4], seed: 42 });
const lRnDrng = mod.Layout2d.fromCoords(init16); svRnDrng.run(lRnDrng);
const svGtsP = mod.TsNetSolver.graphTsne(g16, { backend: mod.TsNetBackend.Exact, stageIterations: [4, 4, 4], seed: 42 });
const lGtsP = mod.Layout2d.fromCoords(init16); svGtsP.run(lGtsP);
const lParams16 = mod.lTsnetKnnParams(16);
const lK16 = lParams16[0];
const lP16 = lParams16[1];
const svLtsP = mod.TsNetSolver.lTsnet(g16, { k: lK16, uniformPerplexity: lP16, backend: mod.TsNetBackend.Exact, seed: 42 });
assert.equal(svLtsP.totalIterations, 500);
const lLtsP = mod.Layout2d.fromCoords(init16); svLtsP.runSteps(lLtsP, 4);
const ltsLr = svLtsP.currentEffectiveLr;
svLtsP.runSteps(lLtsP, 256);
assert.equal(svLtsP.stageIndex, 1);
const svLtsS2 = mod.TsNetSolver.lTsnet(g16, { k: lK16, uniformPerplexity: lP16, backend: mod.TsNetBackend.Exact, stageIterations: [4, 4], lambdaRStage2: 0.4, seed: 42 });
const lLtsS2 = mod.Layout2d.fromCoords(init16); svLtsS2.run(lLtsS2);
const svLtsEx = mod.TsNetSolver.lTsnet(g16, { k: lK16, uniformPerplexity: lP16, backend: mod.TsNetBackend.Exact, exaggeration: 2.0, seed: 42 });
assert.equal(svLtsEx.totalIterations, 500);
const lLtsEx = mod.Layout2d.fromCoords(init16); svLtsEx.run(lLtsEx);
assert.equal(svLtsEx.stageIndex, 1);
assertNonPanicError('wasm/l_tsnet/bad_si3', () => mod.TsNetSolver.lTsnet(g16, { k: lK16, uniformPerplexity: lP16, stageIterations: [4, 4, 4] }));

const gHub300 = mod.Graph.fromEdgeList(301, new Uint32Array(spec.hub300_edges));
const init301 = new Float32Array(spec.init301);
const lHubDef = mod.Layout2d.fromCoords(init301);
const lHub256 = mod.Layout2d.fromCoords(init301);
const lHub32 = mod.Layout2d.fromCoords(init301);
const lHubRnDef = mod.Layout2d.fromCoords(init301);
const lHubRn256 = mod.Layout2d.fromCoords(init301);
const lHubRn32 = mod.Layout2d.fromCoords(init301);
const lHubFast = mod.Layout2d.fromCoords(init301);
const svHubDef = mod.TsNetSolver.rnTsnet(gHub300, { backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42 });
const svHub256 = mod.TsNetSolver.rnTsnet(gHub300, { backend: mod.TsNetBackend.Exact, max2hopPerNode: 256, stageIterations: [2, 2, 2], seed: 42 });
const svHub32 = mod.TsNetSolver.rnTsnet(gHub300, { backend: mod.TsNetBackend.Exact, max2hopPerNode: 32, stageIterations: [2, 2, 2], seed: 42 });
const svHubRnDef = mod.TsNetSolver.fromGraphRowNormalized(gHub300, { backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], seed: 42 });
const svHubRn256 = mod.TsNetSolver.fromGraphRowNormalized(gHub300, { backend: mod.TsNetBackend.Exact, max2hopPerNode: 256, stageIterations: [2, 2, 2], seed: 42 });
const svHubRn32 = mod.TsNetSolver.fromGraphRowNormalized(gHub300, { backend: mod.TsNetBackend.Exact, max2hopPerNode: 32, stageIterations: [2, 2, 2], seed: 42 });
const svHubFast = mod.TsNetSolver.rnTsnetFast(gHub300, { backend: mod.TsNetBackend.Exact, stageIterations: [2, 2, 2], stageTwoHopCaps: [16, 16, 256], seed: 42 });
assert.equal(svHubFast.probabilitiesCsr(), undefined);
assert.ok(svHubFast.toSparseProbabilities().nnz === svHubFast.numEdges && svHubFast.numEdges === 2 * svHubFast.numUndirectedEdges);
assert.ok(svHubFast.toStageSparseProbabilities(0).nnz < svHubFast.numEdges);
assert.ok(svLtsS2.probabilitiesCsr() !== undefined);
svHubDef.run(lHubDef); svHub256.run(lHub256); svHub32.run(lHub32);
svHubRnDef.run(lHubRnDef); svHubRn256.run(lHubRn256); svHubRn32.run(lHubRn32); svHubFast.run(lHubFast);
assert.deepEqual(Array.from(lHubDef.coordsView()), Array.from(lHub256.coordsView()));
assert.notDeepEqual(Array.from(lHubDef.coordsView()), Array.from(lHub32.coordsView()));
assert.deepEqual(Array.from(lHubRnDef.coordsView()), Array.from(lHubRn256.coordsView()));
assert.notDeepEqual(Array.from(lHubRnDef.coordsView()), Array.from(lHubRn32.coordsView()));

const gStar200 = mod.Graph.fromEdgeList(200, new Uint32Array(spec.star200_edges));
const init200 = new Float32Array(spec.init200);
const lRnNocap = mod.Layout2d.fromCoords(init200);
const lRnCap = mod.Layout2d.fromCoords(init200);
const lGtNocap = mod.Layout2d.fromCoords(init200);
const lGtCap = mod.Layout2d.fromCoords(init200);
const svRnNocap = mod.TsNetSolver.rnTsnet(gStar200, { backend: mod.TsNetBackend.Exact, maxStepNorm: null, stageIterations: [30, 2, 2], seed: 42 });
const svRnCap = mod.TsNetSolver.rnTsnet(gStar200, { backend: mod.TsNetBackend.Exact, stageIterations: [30, 2, 2], seed: 42 });
const svGtNocap = mod.TsNetSolver.graphTsne(gStar200, { backend: mod.TsNetBackend.Exact, maxStepNorm: null, stageIterations: [30, 2, 2], seed: 42 });
const svGtCap = mod.TsNetSolver.graphTsne(gStar200, { backend: mod.TsNetBackend.Exact, stageIterations: [30, 2, 2], seed: 42 });
svRnNocap.run(lRnNocap); svRnCap.run(lRnCap); svGtNocap.run(lGtNocap); svGtCap.run(lGtCap);
assert.notDeepEqual(Array.from(lRnNocap.coordsView()), Array.from(lRnCap.coordsView()));
assert.notDeepEqual(Array.from(lGtNocap.coordsView()), Array.from(lGtCap.coordsView()));

const twinC = new Float32Array(spec.twin_coords);
const tdR = new mod.TwinDeclutterer({ iterations: 4 });
const tdS = new mod.TwinDeclutterer({ iterations: 4 });
const lTdR = mod.Layout2d.fromCoords(twinC);
const lTdS = mod.Layout2d.fromCoords(twinC);
tdR.apply(lTdR);
tdS.apply(lTdS);
assert.deepEqual(Array.from(lTdR.coordsView()), Array.from(lTdS.coordsView()));
const lTdFn = mod.Layout2d.fromCoords(twinC);
const passesFn = mod.declutterTwins2d(lTdFn, { iterations: 4 });
assert.deepEqual(Array.from(lTdFn.coordsView()), Array.from(lTdR.coordsView()));
const degOut = [];
for (const flatDeg of [[], [1, 2], [0, 0, 0, 0, 0, 0, 0, 0]]) {
  const arr = new Float32Array(flatDeg);
  const ld = mod.Layout2d.fromCoords(arr);
  assert.ok(mod.declutterTwins2d(ld) >= 0);
  assert.ok(ld.isAllFinite());
  degOut.push(Array.from(ld.coordsView()));
  ld.free?.();
}

const dag5 = mod.Graph.fromEdgeList(5, new Uint32Array([0, 1, 1, 2, 0, 2, 2, 3, 0, 3, 3, 4]), null, true, true);
const tr5 = mod.transitiveReduction(dag5);

const g6W = mod.Graph.fromEdgeList(6, new Uint32Array(spec.w6_edges), new Float32Array(spec.w6_weights), false, true);
const dws = new mod.DijkstraWorkspace(6);
dws.ensureCapacity(8);
const dWs0 = Array.from(dws.dijkstraFrom(g6W, 0), (v) => (Number.isFinite(v) ? v : null));
const dSs0 = Array.from(mod.dijkstraSingleSource(g6W, 0), (v) => (Number.isFinite(v) ? v : null));
const dApsp = Array.from(mod.allPairsDijkstra(g6W), (v) => (Number.isFinite(v) ? v : null));

const nigLbl = new Uint32Array([0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1]);
const nigDet = mod.adjustedPatchNigDetail(mod.Layout2d.fromCoords(init16), nigLbl, { patchRadius: 16, canvasSize: 1024, padFrac: 0.05, seed: 42 }).toRecord();
const gDeg2 = mod.Graph.fromEdgeList(6, new Uint32Array([0, 1, 1, 2]));
const deg6 = mod.layoutDegeneracy(gDeg2, mod.Layout2d.fromCoords(twinC)).toRecord();

const dsNames = mod.listDatasets();
const catLen = mod.datasetCatalog().length;
const ds0 = mod.datasetInfo(dsNames[0]).toRecord();
const gw = mod.generateWeightedGraph(12, { avgDegree: 4, minWeight: 0.2, maxWeight: 1.5, seed: 42 });
const gdag = mod.generateLayeredDag(3, 4, { edgeProb: 0.4, seed: 42 });
const gsbm = mod.generateSbmGraph(new Uint32Array([5, 5]), { pIntra: 0.6, pInter: 0.1, seed: 42 });
const gtor = mod.generateTorusGrid(3, 4, true);
const gico = mod.generateSphericalIcosphere(1);
const gsph = mod.generateSphericalGrid(4, 6);
const ghyp = mod.generateHyperbolicTree(2, 3);

assert.equal(g6W.len(), 6);
assert.equal(g6W.hasEdge(0, 1), true);
assert.equal(g6W.hasEdge(0, 4), false);
assert.equal(g6W.edgeWeight(0, 4), undefined);
assert.ok(Math.abs(g6W.edgeWeight(0, 1) - 1.0) < 1e-6);
assert.equal(g6W.isConnected(), false);
assert.equal(g16.isConnected(), true);
assert.equal(g6W.weightDtype, mod.WeightDtype.Float32);
assertNonPanicError('wasm/dijkstra/oob', () => mod.dijkstraSingleSource(g6W, 99));

const out = {
  autoSm: Array.from(lSm.coordsView()), autoBg: Array.from(lBg.coordsView()),
  autoSmFfts: tsSm.totalFft2dCalls, autoBgFfts: tsBg.totalFft2dCalls,
  stCoords: Array.from(lSt.coordsView()), rnRwCoords: Array.from(lRnRw.coordsView()),
  sgdNewCoords: Array.from(lSgdNew.coordsView()), gmNewCoords: Array.from(lGmNew.coordsView()), gmLrCoords: Array.from(lGmLr.coordsView()),
  siCoords,
  presets: {
    lr0, lr1, ltsLr,
    rnCoords: Array.from(lRnP.coordsView()), rnOvrCoords: Array.from(lRnOvr.coordsView()),
    rnUncCoords: Array.from(lRnUnc.coordsView()), rnBalCoords: Array.from(lRnBal.coordsView()),
    rnDrngCoords: Array.from(lRnDrng.coordsView()), gtsCoords: Array.from(lGtsP.coordsView()),
    ltsCoords: Array.from(lLtsP.coordsView()), ltsS2Coords: Array.from(lLtsS2.coordsView()),
    ltsExCoords: Array.from(lLtsEx.coordsView()),
    hubDefCoords: Array.from(lHubDef.coordsView()),
    hubFastCoords: Array.from(lHubFast.coordsView()),
    rnNocapCoords: Array.from(lRnNocap.coordsView()),
    rnCapCoords: Array.from(lRnCap.coordsView()),
    gtNocapCoords: Array.from(lGtNocap.coordsView()),
    gtCapCoords: Array.from(lGtCap.coordsView()),
  },
  pairsRwLen: pairsRw.num1hop + pairsRw.num2hop,
  tdCoords: Array.from(lTdR.coordsView()), tdClusters: tdR.lastClusterCount, tdMoved: tdR.lastMovedCount, passesFn, degOut,
  tr5Edges: Array.from(tr5.edges()), tr5NumEdges: tr5.numEdges(),
  dWs0, dSs0, dApsp, nigDet, deg6,
  dsNames, catLen, ds0Name: ds0.name,
  synCounts: {
    gw: [gw.numNodes(), gw.numEdges()], gdag: [gdag.numNodes(), gdag.numEdges()],
    gsbm: [gsbm.graph.numNodes(), gsbm.graph.numEdges(), Array.from(gsbm.labels)],
    gtor: [gtor.numNodes(), gtor.numEdges()], gico: [gico.numNodes(), gico.numEdges()],
    gsph: [gsph.numNodes(), gsph.numEdges()], ghyp: [ghyp.numNodes(), ghyp.numEdges()],
  },
  g6Edges: Array.from(g6W.edges()),
};
ghyp.free?.(); gsph.free?.(); gico.free?.(); gtor.free?.(); gsbm.graph.free?.(); gdag.free?.(); gw.free?.();
gDeg2.free?.(); dws.free?.(); g6W.free?.(); tr5.free?.(); dag5.free?.();
lTdFn.free?.(); lTdS.free?.(); lTdR.free?.(); tdS.free?.(); tdR.free?.();
lRnRw.free?.(); tsRnRw.free?.(); lGmLr.free?.(); lGmDog.free?.(); lGmNew.free?.(); gmNew.free?.(); lSgdNew.free?.(); sgdNew.free?.(); pairsRw.free?.(); lSt.free?.(); tsSt.free?.();
probsCsr.free?.(); probsRw.free?.(); lBg.free?.(); tsBg.free?.(); lSm.free?.(); tsSm.free?.();
lRnP.free?.(); svRnP.free?.(); lRnOvr.free?.(); svRnOvr.free?.(); lRnUnc.free?.(); svRnUnc.free?.(); lRnBal.free?.(); svRnBal.free?.(); lRnDrng.free?.(); svRnDrng.free?.(); lGtsP.free?.(); svGtsP.free?.(); lLtsP.free?.(); svLtsP.free?.(); lLtsS2.free?.(); svLtsS2.free?.(); lLtsEx.free?.(); svLtsEx.free?.();
lHubDef.free?.(); svHubDef.free?.(); lHub256.free?.(); svHub256.free?.(); lHub32.free?.(); svHub32.free?.(); lHubFast.free?.(); svHubFast.free?.(); gHub300.free?.();
lRnNocap.free?.(); svRnNocap.free?.(); lRnCap.free?.(); svRnCap.free?.(); lGtNocap.free?.(); svGtNocap.free?.(); lGtCap.free?.(); svGtCap.free?.(); gStar200.free?.();
g260.free?.(); g16.free?.();
console.log(JSON.stringify(out));
"""
    ws = run_node_json(wasm_pkg, node_body, spec_payload)

    max_f32_diff = 0.0
    max_f64_diff = 0.0
    max_f32_diff = max(max_f32_diff, check_array_close("rn/auto_small", l_auto_sm.coords(copy=True).ravel(), ws["autoSm"], 1e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("rn/auto_big", l_auto_bg.coords(copy=True).ravel(), ws["autoBg"], 1e-4))
    assert ts_auto_small.total_fft_2d_calls == ws["autoSmFfts"] == 0
    assert ts_auto_big.total_fft_2d_calls == ws["autoBgFfts"] > 0
    max_f32_diff = max(max_f32_diff, check_array_close("rn/stages", l_st_py.coords(copy=True).ravel(), ws["stCoords"], 1e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("rn/two_step_rw", l_rn_rw.coords(copy=True).ravel(), ws["rnRwCoords"], 1e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("ctor/sgd_new_default", l_sgd_new.coords(copy=True).ravel(), ws["sgdNewCoords"], 1e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("ctor/gumap_new_default", l_gm_new.coords(copy=True).ravel(), ws["gmNewCoords"], 5e-4))
    max_f32_diff = max(max_f32_diff, check_array_close("ctor/gumap_new_lr02", l_gm_lr.coords(copy=True).ravel(), ws["gmLrCoords"], 1e-4))
    for k_si, coords_si in si_coords_py.items():
        max_f32_diff = max(max_f32_diff, check_array_close(f"tsnet/stage_iterations/{k_si}", coords_si, ws["siCoords"][k_si], 1e-4))
    pr_ws = ws["presets"]
    max_f64_diff = max(max_f64_diff, check_array_close("tsnet/presets/lr", [lr0_py, lr1_py, lts_lr_py], [pr_ws["lr0"], pr_ws["lr1"], pr_ws["ltsLr"]], 1e-12))
    for pname, py_lay, ws_k in (
        ("rn_tsnet", l_rn_p, "rnCoords"), ("rn_tsnet_ovr", l_rn_ovr, "rnOvrCoords"),
        ("rn_tsnet_unc", l_rn_unc, "rnUncCoords"), ("rn_tsnet_balanced", l_rn_bal, "rnBalCoords"),
        ("rn_tsnet_drng", l_rn_drng, "rnDrngCoords"), ("graph_tsne", l_gts_p, "gtsCoords"),
        ("l_tsnet", l_lts_p, "ltsCoords"), ("l_tsnet_s2", l_lts_s2, "ltsS2Coords"),
        ("l_tsnet_ex", l_lts_ex, "ltsExCoords"),
        ("rn_tsnet_hub300_def", l_hub_def_py, "hubDefCoords"),
        ("rn_tsnet_fast_hub300", l_hub_fast_py, "hubFastCoords"),
        ("rn_tsnet_max_step_norm_none", l_rn_nocap_py, "rnNocapCoords"),
        ("rn_tsnet_max_step_norm_def", l_rn_cap_py, "rnCapCoords"),
        ("graph_tsne_max_step_norm_none", l_gt_nocap_py, "gtNocapCoords"),
        ("graph_tsne_max_step_norm_def", l_gt_cap_py, "gtCapCoords"),
    ):
        max_f32_diff = max(max_f32_diff, check_array_close(f"tsnet/presets/{pname}", py_lay.coords(copy=True).ravel(), pr_ws[ws_k], 1e-4))
    assert len(pairs_rw.u1()) + len(pairs_rw.u2()) == ws["pairsRwLen"]
    max_f32_diff = max(max_f32_diff, check_array_close("declutter/coords", l_td_r.coords(copy=True).ravel(), ws["tdCoords"], 1e-5))
    assert td_r.last_cluster_count == ws["tdClusters"]
    assert td_r.last_moved_count == ws["tdMoved"]
    assert passes_32 == ws["passesFn"]
    for idx_deg, arr_deg in enumerate(deg_out_py):
        max_f32_diff = max(max_f32_diff, check_array_close(f"declutter/deg/{idx_deg}", arr_deg, ws["degOut"][idx_deg], 1e-5))
    assert tr5.num_edges == ws["tr5NumEdges"] == 4
    assert list(tr5.edges().ravel()) == ws["tr5Edges"]

    py_d_ss0 = [float(v) if np.isfinite(v) else None for v in d_ss0]
    py_apsp = [float(v) if np.isfinite(v) else None for v in d_apsp.ravel()]
    assert [v is None for v in py_d_ss0] == [v is None for v in ws["dSs0"]]
    assert [v is None for v in py_apsp] == [v is None for v in ws["dApsp"]]
    max_f64_diff = max(max_f64_diff, check_array_close(
        "dijkstra/ss", [v for v in py_d_ss0 if v is not None], [v for v in ws["dSs0"] if v is not None], 1e-6
    ))
    max_f64_diff = max(max_f64_diff, check_array_close(
        "dijkstra/apsp", [v for v in py_apsp if v is not None], [v for v in ws["dApsp"] if v is not None], 1e-6
    ))

    for pk, wk in (("nig", "nig"), ("h_obs", "hObs"), ("h_null", "hNull"), ("singleton_patch_ratio", "singletonPatchRatio")):
        max_f64_diff = max(max_f64_diff, check_array_close(f"nig/{pk}", [nig_det_py[pk]], [ws["nigDet"][wk]], 1e-10))
    assert nig_det_py["num_nonempty_patches"] == ws["nigDet"]["numNonemptyPatches"]
    assert nig_det_py["is_degenerate"] == ws["nigDet"]["isDegenerate"]
    max_f64_diff = max(max_f64_diff, check_array_close("deg/excess_dup", [deg6_py["excess_duplicate_ratio"]], [ws["deg6"]["excessDuplicateRatio"]], 1e-12))
    max_f64_diff = max(max_f64_diff, check_array_close("deg/near_col", [deg6_py["near_collision_ratio"]], [ws["deg6"]["nearCollisionRatio"]], 1e-12))

    assert ds_names == ws["dsNames"] and len(cat) == ws["catLen"] and ds_first.name == ws["ds0Name"]
    assert (gw.num_nodes, gw.num_edges) == tuple(ws["synCounts"]["gw"])
    assert (gdag.num_nodes, gdag.num_edges) == tuple(ws["synCounts"]["gdag"])
    assert (gsbm.num_nodes, gsbm.num_edges, list(sbm_lbl)) == tuple(ws["synCounts"]["gsbm"])
    assert (gtor.num_nodes, gtor.num_edges) == tuple(ws["synCounts"]["gtor"])
    assert (gico.num_nodes, gico.num_edges) == tuple(ws["synCounts"]["gico"])
    assert (gsph.num_nodes, gsph.num_edges) == tuple(ws["synCounts"]["gsph"])
    assert (ghyp.num_nodes, ghyp.num_edges) == tuple(ws["synCounts"]["ghyp"])
    assert list(g6_w.edges().ravel()) == ws["g6Edges"]

    return [{
        "case": "cross_target_rn_tsnet_declutter_dijkstra_py_vs_wasm",
        "status": "pass",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "max_f32_diff": round(max_f32_diff, 12),
        "max_f64_diff": round(max_f64_diff, 12),
    }]
