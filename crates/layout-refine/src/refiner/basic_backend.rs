use egraph_core::{CoreResult, DeterministicRng, IterativeSolver, Layout2d, Scalar, VisitStamp};
use egraph_layout_sgd::{SgdPairBuffer, SgdScheduleConfig, SgdScheduleKind, SgdSolver};
use egraph_spatial_trees::{KdQueryScratch, StaticKdTree};

use super::backend::{
    BasicSpatialIntruderBackend, SpatialIntruderBackend, SpatialRefinerRoundParams,
};
use super::config::TwoHopRefinerStrategy;
use super::helpers::{
    fast_hypot_f64, has_common_non_hub_neighbor, push_pair_buffer, sample_normal_pair,
};
use super::stats::SpatialRefinerRoundStats;

/// Mutable scratch workspace retained by [`BasicSpatialIntruderBackend`].
#[derive(Debug, Clone)]
pub struct BasicSpatialIntruderState {
    kd_scratch: KdQueryScratch,
    knn_scratch: Vec<(usize, f64)>,
    r_knn: Vec<f64>,
    s_indptr: Vec<usize>,
    s_indices: Vec<u32>,
    coincident: Vec<bool>,
    stamp: VisitStamp,
    coords_jit: Vec<[f64; 2]>,
    allocated_k_eff: usize,
}

impl BasicSpatialIntruderState {
    fn new(num_nodes: usize) -> Self {
        Self {
            kd_scratch: KdQueryScratch::with_capacity(0),
            knn_scratch: Vec::new(),
            r_knn: vec![0.0_f64; num_nodes],
            s_indptr: Vec::new(),
            s_indices: Vec::new(),
            coincident: vec![false; num_nodes],
            stamp: VisitStamp::new(num_nodes),
            coords_jit: Vec::new(),
            allocated_k_eff: 0,
        }
    }

    fn sync_k_capacity(&mut self, params: &SpatialRefinerRoundParams<'_>) {
        let n = params.coords_f64.len();
        if self.s_indptr.len() != n + 1 || params.k_eff_round > self.allocated_k_eff {
            self.s_indptr.clear();
            self.s_indptr.reserve(n + 1);
            self.s_indptr.push(0usize);
            let mut s_acc = 0usize;
            for &ku in params.k_arr {
                s_acc += ku;
                self.s_indptr.push(s_acc);
            }
            self.s_indices.resize(s_acc, 0u32);
            self.kd_scratch = KdQueryScratch::with_capacity(params.k_eff_round);
            self.knn_scratch.reserve(
                params
                    .k_eff_round
                    .saturating_sub(self.knn_scratch.capacity()),
            );
            self.allocated_k_eff = params.k_eff_round;
        }
    }

    #[inline]
    fn in_s_both(&self, params: &SpatialRefinerRoundParams<'_>, u: usize, v: usize) -> bool {
        let u32_u = u as u32;
        let v32_v = v as u32;
        let ku = params.row_k(u);
        let row_u = &self.s_indices[self.s_indptr[u]..self.s_indptr[u] + ku];
        if row_u.binary_search(&v32_v).is_err() {
            return false;
        }
        let kv = params.row_k(v);
        let row_v = &self.s_indices[self.s_indptr[v]..self.s_indptr[v] + kv];
        row_v.binary_search(&u32_u).is_ok()
    }

    fn populate_spatial_knn(
        &mut self,
        params: &SpatialRefinerRoundParams<'_>,
        tree: &StaticKdTree<2, f64>,
        tol_coinc_sq: f64,
        detect_coincident: bool,
    ) -> CoreResult<bool> {
        let n = params.coords_f64.len();
        let mut any_coincident = false;
        for u in 0..n {
            let ku = params.row_k(u);
            let k_q = if detect_coincident { ku.max(1) } else { ku };
            if k_q == 0 {
                self.r_knn[u] = params.d_floor;
                continue;
            }
            tree.k_nearest_excluding_self_with_scratch(
                u,
                k_q,
                &mut self.kd_scratch,
                &mut self.knn_scratch,
            )?;
            if detect_coincident
                && let Some(&(_, d2)) = self.knn_scratch.first()
                && d2 <= tol_coinc_sq
            {
                self.coincident[u] = true;
                any_coincident = true;
            }
            if ku == 0 {
                self.r_knn[u] = params.d_floor;
            } else {
                let mut last_d = params.d_floor;
                if let Some(&(_, d2)) = self
                    .knn_scratch
                    .get(ku - 1)
                    .or_else(|| self.knn_scratch.last())
                {
                    last_d = if d2 > 0.0 && d2.is_finite() {
                        d2.sqrt()
                    } else {
                        0.0
                    };
                }
                self.r_knn[u] = last_d.max(params.d_floor);

                let s_start = self.s_indptr[u];
                let s_end = s_start + ku;
                let s_row = &mut self.s_indices[s_start..s_end];
                let mut fallback_v = ((u + 1) % n) as u32;
                for (idx_k, slot) in s_row.iter_mut().enumerate() {
                    if let Some(&(nbr, _)) = self.knn_scratch.get(idx_k) {
                        fallback_v = nbr as u32;
                    }
                    *slot = fallback_v;
                }
                s_row.sort_unstable();
            }
        }
        Ok(any_coincident)
    }
}

impl<S: Scalar> SpatialIntruderBackend<S> for BasicSpatialIntruderBackend {
    type State = BasicSpatialIntruderState;

    #[inline]
    fn validate(&self) -> CoreResult<()> {
        Ok(())
    }

    #[inline]
    fn init_state(&self, num_nodes: usize) -> CoreResult<Self::State> {
        Ok(BasicSpatialIntruderState::new(num_nodes))
    }

    fn run_round(
        &self,
        state: &mut Self::State,
        params: &SpatialRefinerRoundParams<'_>,
        layout: &mut Layout2d<S>,
    ) -> CoreResult<SpatialRefinerRoundStats> {
        let n = params.coords_f64.len();
        state.sync_k_capacity(params);

        let r = params.round;
        let round_seed = (params
            .config
            .seed
            .wrapping_add((r as u64).wrapping_mul(1009)))
            & 0xFFFF_FFFF;

        // Single spatial k-NN pass (k_q = ku.max(1)) detects near-coincident nodes simultaneously.
        let tol_coinc = 1e-12 * params.initial_scale;
        let tol_coinc_sq = tol_coinc * tol_coinc;
        state.coincident.fill(false);
        let any_coincident = state.populate_spatial_knn(params, params.tree, tol_coinc_sq, true)?;

        let active_coords: &[[f64; 2]] = if any_coincident {
            state.coords_jit.clear();
            state.coords_jit.extend_from_slice(params.coords_f64);
            let mut rng_jit = DeterministicRng::from_seed_u64(round_seed);
            let jit_std = 1e-4 * params.initial_scale;
            let (xs_mut, ys_mut) = layout.xy_mut();
            for u in 0..n {
                if state.coincident[u] {
                    let (jx, jy) = sample_normal_pair(&mut rng_jit, jit_std);
                    let nx = state.coords_jit[u][0] + jx;
                    let ny = state.coords_jit[u][1] + jy;
                    if nx.is_finite() && ny.is_finite() {
                        xs_mut[u] = S::from_f64(nx);
                        ys_mut[u] = S::from_f64(ny);
                        state.coords_jit[u] = [xs_mut[u].to_f64(), ys_mut[u].to_f64()];
                    }
                }
            }
            let rebuilt_tree = StaticKdTree::<2, f64>::build(&state.coords_jit)?;
            let _ = state.populate_spatial_knn(params, &rebuilt_tree, tol_coinc_sq, false)?;
            &state.coords_jit
        } else {
            params.coords_f64
        };

        // Emit active pairs directly into a single SgdPairBuffer ([FN/A2, A1, FP, SEP])
        // with zero extra allocations before handing ownership to SgdSolver::from_pair_buffer.
        let mut pair_buf = SgdPairBuffer::<S>::with_capacity(params.u1.len());

        let sep_enabled = params.config.min_sep_ratio > 0.0 && params.config.w_sep > 0.0;
        let d_sep_tgt = (params.config.min_sep_ratio * params.initial_scale).max(params.d_floor);
        let mut sep_candidates: Vec<(u32, u32)> = Vec::new();
        let mut fp_covered_sep: Vec<(u32, u32)> = Vec::new();

        // 1. Tier 2: 2-hop False Negatives F- and/or 2-hop Anchors A2.
        let mut n_fn_2hop = 0usize;
        let mut n_anc_2hop = 0usize;
        if params.config.w_fn > 0.0 || params.config.w_anchor2 > 0.0 {
            let mut emit_2hop = |ui: usize, vi: usize, u_u32: u32, v_u32: u32| -> CoreResult<()> {
                let dx = active_coords[ui][0] - active_coords[vi][0];
                let dy = active_coords[ui][1] - active_coords[vi][1];
                let d2_curr = fast_hypot_f64(dx, dy);
                if sep_enabled && d2_curr < d_sep_tgt {
                    sep_candidates.push(if u_u32 < v_u32 {
                        (u_u32, v_u32)
                    } else {
                        (v_u32, u_u32)
                    });
                    return Ok(());
                }
                let d2_safe = d2_curr.max(params.d_floor);

                let mut emitted_fn = false;
                if params.config.w_fn > 0.0 && !state.in_s_both(params, ui, vi) {
                    let r_pair_fn = 0.5 * (state.r_knn[ui] + state.r_knn[vi]);
                    let d2_fn_tgt = params
                        .d_floor
                        .max((params.config.fn_shrink * d2_curr).max(0.9 * r_pair_fn));
                    if d2_curr > d2_fn_tgt {
                        emitted_fn = true;
                        let w = (params.config.w_anchor2 + params.config.w_fn)
                            / (d2_fn_tgt * d2_fn_tgt);
                        if push_pair_buffer(&mut pair_buf, u_u32, v_u32, false, d2_fn_tgt, w)? {
                            n_fn_2hop += 1;
                            if params.config.w_anchor2 > 0.0 {
                                n_anc_2hop += 1;
                            }
                        }
                    }
                }
                if !emitted_fn && params.config.w_anchor2 > 0.0 {
                    let w = params.config.w_anchor2 / (d2_safe * d2_safe);
                    if push_pair_buffer(&mut pair_buf, u_u32, v_u32, false, d2_safe, w)? {
                        n_anc_2hop += 1;
                    }
                }
                Ok(())
            };

            if let Some(adj2) = params.adj2 {
                for u in 0..n {
                    let u_u32 = u as u32;
                    for &v_u32 in adj2.neighbors(u) {
                        if u_u32 < v_u32 {
                            emit_2hop(u, v_u32 as usize, u_u32, v_u32)?;
                        }
                    }
                }
            } else {
                for (&u_u32, &v_u32) in params.u2_hub.iter().zip(params.v2_hub.iter()) {
                    emit_2hop(u_u32 as usize, v_u32 as usize, u_u32, v_u32)?;
                }
            }
        }

        // 2. Tier 1: 1-hop Anchors A1 (protect 1-hop lengths; gentle w_fn boost for elongated missing 1-hop).
        let mut n_1hop_fn = 0usize;
        let mut n_anc_1hop = 0usize;
        for (&u_u32, &v_u32) in params.u1.iter().zip(params.v1.iter()) {
            let ui = u_u32 as usize;
            let vi = v_u32 as usize;
            let dx = active_coords[ui][0] - active_coords[vi][0];
            let dy = active_coords[ui][1] - active_coords[vi][1];
            let d1_curr = fast_hypot_f64(dx, dy);
            if sep_enabled && d1_curr < d_sep_tgt {
                sep_candidates.push(if u_u32 < v_u32 {
                    (u_u32, v_u32)
                } else {
                    (v_u32, u_u32)
                });
                continue;
            }
            let d1_safe = d1_curr.max(params.d_floor);

            let (d1, w1) = if params.config.w_fn > 0.0 {
                let in_both = state.in_s_both(params, ui, vi);
                let r_pair_1 = 0.5 * (state.r_knn[ui] + state.r_knn[vi]);
                let d1_fn_tgt = params
                    .d_floor
                    .max((params.config.fn_shrink * d1_curr).max(0.9 * r_pair_1));
                let is_1hop_fn = !in_both && (d1_curr > d1_fn_tgt);
                if is_1hop_fn {
                    n_1hop_fn += 1;
                    (
                        d1_fn_tgt,
                        (params.config.w_anchor + params.config.w_fn) / (d1_fn_tgt * d1_fn_tgt),
                    )
                } else {
                    (d1_safe, params.config.w_anchor / (d1_safe * d1_safe))
                }
            } else {
                (d1_safe, params.config.w_anchor / (d1_safe * d1_safe))
            };

            if push_pair_buffer(&mut pair_buf, u_u32, v_u32, false, d1, w1)? {
                n_anc_1hop += 1;
            }
        }

        // 3. Tier 3: False positives F+ (strictly > 2-hop, one-sided hinge d_curr < d_fp_target).
        let mut n_fp = 0usize;
        if params.config.w_fp > 0.0 && !state.s_indices.is_empty() {
            let fp_is_hinge = params.config.hinge_fp;
            let mut fp_candidates: Vec<(u32, u32)> = Vec::new();
            for u in 0..n {
                let ku = params.row_k(u);
                if ku == 0 {
                    continue;
                }
                let s_start = state.s_indptr[u];
                let s_row = &state.s_indices[s_start..s_start + ku];
                state.stamp.clear();
                state.stamp.mark(u);
                let n1_u = params.adj1.neighbors(u);
                for &w in n1_u {
                    state.stamp.mark(w as usize);
                }
                if let Some(adj2) = params.adj2 {
                    for &w in adj2.neighbors(u) {
                        state.stamp.mark(w as usize);
                    }
                    for &v in s_row {
                        if !state.stamp.is_visited(v as usize) {
                            let u_u32 = u as u32;
                            fp_candidates.push(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                        }
                    }
                } else if matches!(
                    params.config.two_hop_strategy,
                    TwoHopRefinerStrategy::OneHopOnly
                ) {
                    for &v in s_row {
                        if !state.stamp.is_visited(v as usize) {
                            let u_u32 = u as u32;
                            fp_candidates.push(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                        }
                    }
                } else {
                    for &v in s_row {
                        let vi = v as usize;
                        if state.stamp.is_visited(vi) {
                            continue;
                        }
                        let n1_v = params.adj1.neighbors(vi);
                        if !has_common_non_hub_neighbor(
                            n1_u,
                            n1_v,
                            &state.stamp,
                            params.deg,
                            params.non_hub_thresh,
                        ) {
                            let u_u32 = u as u32;
                            fp_candidates.push(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                        }
                    }
                }
            }

            fp_candidates.sort_unstable();
            fp_candidates.dedup();
            for (u_u32, v_u32) in fp_candidates {
                let ui = u_u32 as usize;
                let vi = v_u32 as usize;
                let r_pair_fp = if params.row_k(ui) == 0 {
                    state.r_knn[vi]
                } else if params.row_k(vi) == 0 {
                    state.r_knn[ui]
                } else {
                    0.5 * (state.r_knn[ui] + state.r_knn[vi])
                };
                let d_fp_tgt = (params.config.margin_scale * r_pair_fp).max(params.d_floor);
                let dx = active_coords[ui][0] - active_coords[vi][0];
                let dy = active_coords[ui][1] - active_coords[vi][1];
                let d_fp_curr = fast_hypot_f64(dx, dy);
                if d_fp_curr < d_fp_tgt {
                    // Defer to the stronger separation hinge when sep_enabled and d_fp_tgt < d_sep_tgt.
                    if sep_enabled && d_fp_curr < d_sep_tgt && d_fp_tgt < d_sep_tgt {
                        sep_candidates.push((u_u32, v_u32));
                        continue;
                    }
                    let w = params.config.w_fp / (d_fp_tgt * d_fp_tgt);
                    if push_pair_buffer(&mut pair_buf, u_u32, v_u32, fp_is_hinge, d_fp_tgt, w)? {
                        n_fp += 1;
                        if sep_enabled && d_fp_curr < d_sep_tgt {
                            fp_covered_sep.push((u_u32, v_u32));
                        }
                    }
                }
            }
        }

        // 4. Opt-in short-range minimum separation hinges (cures closed-twin collapse & zero-length edges).
        let mut n_sep = 0usize;
        if sep_enabled {
            if !state.s_indices.is_empty() {
                for u in 0..n {
                    let ku = params.row_k(u);
                    if ku == 0 {
                        continue;
                    }
                    let s_start = state.s_indptr[u];
                    let s_row = &state.s_indices[s_start..s_start + ku];
                    let ux = active_coords[u][0];
                    let uy = active_coords[u][1];
                    let u_u32 = u as u32;
                    for &v in s_row {
                        let vi = v as usize;
                        let d_curr =
                            fast_hypot_f64(ux - active_coords[vi][0], uy - active_coords[vi][1]);
                        if d_curr < d_sep_tgt {
                            sep_candidates.push(if u_u32 < v { (u_u32, v) } else { (v, u_u32) });
                        }
                    }
                }
            }
            sep_candidates.sort_unstable();
            sep_candidates.dedup();
            let w_sep_pair = params.config.w_sep / (d_sep_tgt * d_sep_tgt);
            for (u_u32, v_u32) in sep_candidates {
                if !fp_covered_sep.is_empty()
                    && fp_covered_sep.binary_search(&(u_u32, v_u32)).is_ok()
                {
                    continue;
                }
                let ui = u_u32 as usize;
                let vi = v_u32 as usize;
                let d_curr = fast_hypot_f64(
                    active_coords[ui][0] - active_coords[vi][0],
                    active_coords[ui][1] - active_coords[vi][1],
                );
                if d_curr < d_sep_tgt
                    && push_pair_buffer(&mut pair_buf, u_u32, v_u32, true, d_sep_tgt, w_sep_pair)?
                {
                    n_sep += 1;
                }
            }
        }

        let n_fn = n_fn_2hop + n_1hop_fn;
        let n_anc = n_anc_1hop + n_anc_2hop;
        let n_tot_valid = pair_buf.len();

        // Early stop when zero active intruders/stragglers/collapsed pairs exist so clean layouts remain untouched.
        if (n_fp == 0 && n_fn == 0 && n_sep == 0) || n_tot_valid == 0 {
            return Ok(SpatialRefinerRoundStats {
                round: r + 1,
                n_anchors: 0,
                n_fn: 0,
                n_fp: 0,
                n_sep: 0,
                n_pairs_total: 0,
                skipped: true,
            });
        }

        pair_buf.condition_weights(params.config.max_weight_ratio)?;

        let scale_r = params.config.round_decay.powi(r as i32);
        let sched = SgdScheduleConfig::new(params.config.sgd_iterations)
            .with_eps(params.config.eps)
            .with_kind(SgdScheduleKind::Exponential)
            .with_step_scale(scale_r);

        let mut sgd = SgdSolver::<Layout2d<S>>::from_pair_buffer(n, pair_buf, sched, round_seed)?;
        sgd.run(layout)?;
        layout.validate_finite()?;

        Ok(SpatialRefinerRoundStats {
            round: r + 1,
            n_anchors: n_anc,
            n_fn,
            n_fp,
            n_sep,
            n_pairs_total: n_tot_valid,
            skipped: false,
        })
    }
}
