use std::marker::PhantomData;

use egraph_core::{CoreError, CoreResult, Graph, Layout2d, LayoutTransform, Scalar};

use super::adaptive::{
    ExternalAngleScratch, GOLDEN_ANGLE, compute_adaptive_radii, compute_cluster_targets_with_graph,
};
use super::clearance::{ClearanceIndex, build_cell_runs, dedup_sorted_points};
use super::config::{ClearanceMarginPolicy, ClusterPlacementPolicy, TwinDeclutterConfig};
use super::polytope::compute_asymmetric_polytope_radii;

/// In-place 2D layout transform that resolves exact duplicate and near-twin node overlaps using a
/// 3x3 spatial hash, cluster-centroid `StaticKdTree` clearance queries, and golden-angle
/// Vogel spiral micro-offsets.
#[derive(Debug, Clone)]
pub struct TwinDeclutterer<S: Scalar = f64> {
    config: TwinDeclutterConfig,
    last_pass_count: usize,
    last_cluster_count: usize,
    last_moved_count: usize,
    last_min_pair_conflict_count: usize,
    _marker: PhantomData<S>,
}

impl<S: Scalar> TwinDeclutterer<S> {
    /// Creates a new [`TwinDeclutterer`] validated against `config`.
    pub fn new(config: TwinDeclutterConfig) -> CoreResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            last_pass_count: 0,
            last_cluster_count: 0,
            last_moved_count: 0,
            last_min_pair_conflict_count: 0,
            _marker: PhantomData,
        })
    }

    /// Returns the configuration used by this transform.
    #[inline]
    pub fn config(&self) -> &TwinDeclutterConfig {
        &self.config
    }

    /// Returns the number of decluttering passes executed in the most recent `apply` call.
    #[inline]
    pub fn last_pass_count(&self) -> usize {
        self.last_pass_count
    }

    /// Returns the number of twin clusters detected in the most recent pass.
    #[inline]
    pub fn last_cluster_count(&self) -> usize {
        self.last_cluster_count
    }

    /// Returns the cumulative number of vertices repositioned in the most recent `apply` call.
    #[inline]
    pub fn last_moved_count(&self) -> usize {
        self.last_moved_count
    }

    /// Returns the count of clusters in the most recent pass where
    /// `AdaptiveKnnPreserving` radius `rho_A^*` was strictly smaller than `r_need`.
    #[inline]
    pub fn last_min_pair_conflict_count(&self) -> usize {
        self.last_min_pair_conflict_count
    }

    /// Runs twin/near-twin decluttering in-place on `layout` using `graph` topology for
    /// external-neighbor centroid angular placement policies.
    pub fn apply_with_graph<W>(
        &mut self,
        layout: &mut Layout2d<S>,
        graph: &Graph<W>,
    ) -> CoreResult<()> {
        layout.validate_finite()?;
        if graph.num_nodes() != layout.len() {
            return Err(CoreError::dimension_mismatch(
                layout.len(),
                graph.num_nodes(),
                "TwinDeclutterer::apply_with_graph",
            ));
        }
        self.apply_inner(layout, Some(graph))
    }
}

/// Runs twin/near-twin decluttering in-place on `layout`, returning the number of passes executed.
pub fn declutter_twins_2d<S: Scalar>(
    layout: &mut Layout2d<S>,
    config: &TwinDeclutterConfig,
) -> CoreResult<usize> {
    let mut declutterer = TwinDeclutterer::new(config.clone())?;
    declutterer.apply(layout)?;
    Ok(declutterer.last_pass_count())
}

/// Runs twin/near-twin decluttering in-place on `layout` with explicit graph topology,
/// returning the number of passes executed.
pub fn declutter_twins_2d_with_graph<S: Scalar, W>(
    layout: &mut Layout2d<S>,
    graph: &Graph<W>,
    config: &TwinDeclutterConfig,
) -> CoreResult<usize> {
    let mut declutterer = TwinDeclutterer::new(config.clone())?;
    declutterer.apply_with_graph(layout, graph)?;
    Ok(declutterer.last_pass_count())
}

struct UnionFind {
    parent: Vec<u32>,
    size: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] as usize != x {
            let p = self.parent[x] as usize;
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.size[ra] < self.size[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra as u32;
        self.size[ra] += self.size[rb];
    }
}

#[inline]
fn canonical_f64<S: Scalar>(val: S) -> f64 {
    let f = val.to_f64();
    if f == 0.0 { 0.0 } else { f }
}

#[inline]
fn clamp_finite_scalar<S: Scalar>(val: f64) -> S {
    let max_abs = if std::mem::size_of::<S>() == 4 {
        f64::from(f32::MAX)
    } else {
        f64::MAX
    };
    S::from_f64(val.clamp(-max_abs, max_abs))
}

impl<S: Scalar> TwinDeclutterer<S> {
    fn apply_inner<W>(
        &mut self,
        target: &mut Layout2d<S>,
        graph: Option<&Graph<W>>,
    ) -> CoreResult<()> {
        self.last_pass_count = 0;
        self.last_cluster_count = 0;
        self.last_moved_count = 0;
        self.last_min_pair_conflict_count = 0;

        let n = target.len();
        if n <= 1 {
            self.last_cluster_count = n;
            return Ok(());
        }

        let mut ext_scratch =
            if self.config.placement_policy != ClusterPlacementPolicy::VogelVertexOrder {
                ExternalAngleScratch::with_nodes(n)
            } else {
                ExternalAngleScratch::default()
            };
        let mut target_buf = Vec::new();
        let mut total_moved = 0usize;
        for _ in 0..self.config.iterations {
            let (done, moved) =
                self.run_single_pass(target, graph, &mut ext_scratch, &mut target_buf)?;
            total_moved += moved;
            if done {
                break;
            }
        }
        self.last_moved_count = total_moved;
        Ok(())
    }

    fn run_single_pass<W>(
        &mut self,
        layout: &mut Layout2d<S>,
        graph: Option<&Graph<W>>,
        ext_scratch: &mut ExternalAngleScratch,
        target_buf: &mut Vec<(usize, f64, f64)>,
    ) -> CoreResult<(bool, usize)> {
        let n = layout.len();

        // Canonicalize `-0.0 -> +0.0` in f64 workspace and detect bounding box.
        let mut fx = Vec::with_capacity(n);
        let mut fy = Vec::with_capacity(n);
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        {
            let (xs_mut, ys_mut) = layout.xy_mut();
            for i in 0..n {
                if xs_mut[i].to_f64() == 0.0 && xs_mut[i].to_f64().is_sign_negative() {
                    xs_mut[i] = S::ZERO;
                }
                if ys_mut[i].to_f64() == 0.0 && ys_mut[i].to_f64().is_sign_negative() {
                    ys_mut[i] = S::ZERO;
                }
                let x = canonical_f64(xs_mut[i]);
                let y = canonical_f64(ys_mut[i]);
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                fx.push(x);
                fy.push(y);
            }
        }

        let raw_diag = (max_x - min_x).hypot(max_y - min_y);
        // Scale down by 4.0 only when finite coordinates span across `[-1e308, +1e308]` so
        // `max_x - min_x` or `hypot` would overflow `f64::MAX`.
        let coord_scale = if raw_diag.is_finite() { 1.0 } else { 4.0 };
        if coord_scale != 1.0 {
            let inv_scale = 1.0 / coord_scale;
            for v in &mut fx {
                *v *= inv_scale;
            }
            for v in &mut fy {
                *v *= inv_scale;
            }
            min_x *= inv_scale;
            max_x *= inv_scale;
            min_y *= inv_scale;
            max_y *= inv_scale;
        }
        let diag = (max_x - min_x).hypot(max_y - min_y);
        if diag <= self.config.degenerate_diag_eps {
            // All nodes collapsed at a single point: fan out on a unit-radius Vogel spiral.
            // Divide before summing so large finite coordinates (e.g. `1e308`) never overflow.
            let inv_n = 1.0 / (n as f64);
            let cx_sum = fx.iter().map(|&v| v * inv_n).sum::<f64>();
            let cy_sum = fy.iter().map(|&v| v * inv_n).sum::<f64>();
            let cx = if cx_sum.is_finite() { cx_sum } else { fx[0] } * coord_scale;
            let cy = if cy_sum.is_finite() { cy_sum } else { fy[0] } * coord_scale;
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by(|&a, &b| {
                fx[a]
                    .total_cmp(&fx[b])
                    .then_with(|| fy[a].total_cmp(&fy[b]))
                    .then_with(|| a.cmp(&b))
            });
            let (xs_mut, ys_mut) = layout.xy_mut();
            for (k, &vid) in order.iter().enumerate() {
                let theta = (k as f64) * GOLDEN_ANGLE;
                let r = (((k as f64) + 0.5) * inv_n).sqrt();
                xs_mut[vid] = clamp_finite_scalar(cx + r * theta.cos());
                ys_mut[vid] = clamp_finite_scalar(cy + r * theta.sin());
            }
            self.last_cluster_count = 1;
            self.last_pass_count += 1;
            return Ok((true, n));
        }

        // Step 1: Lexicographic exact deduplication into unique coordinate points.
        let (ux, uy, vert_to_uniq) = dedup_sorted_points(&fx, &fy);
        let n_uniq = ux.len();

        // Step 2: 3x3 spatial hash with 4 half-neighbors + Union-Find over unique points.
        let mut uf = UnionFind::new(n_uniq);
        let eps = self.config.eps_rel * diag;
        let eps_sq = eps * eps;
        if eps > 0.0 && n_uniq >= 2 {
            let (cells, runs) = build_cell_runs(&ux, &uy, min_x, max_x, min_y, max_y, eps);

            let mut next_row_idx = 0usize;
            for r_idx in 0..runs.len() {
                let (gy, gx, s0, e0) = runs[r_idx];
                // Intra-cell pairwise merges.
                for i in s0..e0 {
                    let ua = cells[i].2 as usize;
                    for &(_, _, ub_u32) in &cells[(i + 1)..e0] {
                        let ub = ub_u32 as usize;
                        if uf.find(ua) == uf.find(ub) {
                            continue;
                        }
                        let dx = (ux[ua] - ux[ub]).abs();
                        if dx > eps {
                            continue;
                        }
                        let dy = (uy[ua] - uy[ub]).abs();
                        if dy > eps {
                            continue;
                        }
                        let d2 = dx * dx + dy * dy;
                        let close = if d2.is_finite() && eps_sq.is_finite() && eps_sq > 0.0 {
                            d2 <= eps_sq
                        } else {
                            dx.hypot(dy) <= eps
                        };
                        if close {
                            uf.union(ua, ub);
                        }
                    }
                }
                let merge_neighbor_run = |s1: usize, e1: usize, uf: &mut UnionFind| {
                    for &(_, _, ua_u32) in &cells[s0..e0] {
                        let ua = ua_u32 as usize;
                        for &(_, _, ub_u32) in &cells[s1..e1] {
                            let ub = ub_u32 as usize;
                            if uf.find(ua) == uf.find(ub) {
                                continue;
                            }
                            let dx = (ux[ua] - ux[ub]).abs();
                            if dx > eps {
                                continue;
                            }
                            let dy = (uy[ua] - uy[ub]).abs();
                            if dy > eps {
                                continue;
                            }
                            let d2 = dx * dx + dy * dy;
                            let close = if d2.is_finite() && eps_sq.is_finite() && eps_sq > 0.0 {
                                d2 <= eps_sq
                            } else {
                                dx.hypot(dy) <= eps
                            };
                            if close {
                                uf.union(ua, ub);
                            }
                        }
                    }
                };
                // 1) Right neighbor `(gy, gx + 1)` can only be `runs[r_idx + 1]`.
                if r_idx + 1 < runs.len() {
                    let (ry, rx, s1, e1) = runs[r_idx + 1];
                    if ry == gy && rx == gx + 1 {
                        merge_neighbor_run(s1, e1, &mut uf);
                    }
                }
                // 2) Upper-row neighbors `(gy + 1, gx - 1..=gx + 1)` in monotonic sweep order.
                let next_gy = gy + 1;
                let min_gx = gx.saturating_sub(1);
                let max_gx = gx.saturating_add(1);
                while next_row_idx < runs.len()
                    && (runs[next_row_idx].0 < next_gy
                        || (runs[next_row_idx].0 == next_gy && runs[next_row_idx].1 < min_gx))
                {
                    next_row_idx += 1;
                }
                let mut scan = next_row_idx;
                while scan < runs.len() && runs[scan].0 == next_gy && runs[scan].1 <= max_gx {
                    merge_neighbor_run(runs[scan].2, runs[scan].3, &mut uf);
                    scan += 1;
                }
            }
        }

        // Step 3: Compact components into cluster IDs `0..n_clusters`.
        let mut root_to_cluster = vec![u32::MAX; n_uniq];
        let mut vert_cluster = vec![0u32; n];
        let mut cluster_sizes: Vec<usize> = Vec::new();
        for i in 0..n {
            let root = uf.find(vert_to_uniq[i] as usize);
            let cid = if root_to_cluster[root] == u32::MAX {
                let next_id = cluster_sizes.len() as u32;
                root_to_cluster[root] = next_id;
                cluster_sizes.push(0);
                next_id
            } else {
                root_to_cluster[root]
            };
            vert_cluster[i] = cid;
            cluster_sizes[cid as usize] += 1;
        }
        let n_clusters = cluster_sizes.len();
        self.last_cluster_count = n_clusters;

        let max_cluster_size = cluster_sizes.iter().copied().max().unwrap_or(0);
        if max_cluster_size < 2 {
            return Ok((true, 0));
        }

        // Step 4: Group vertices by cluster and compute cluster centroids for StaticKdTree.
        // Divide before summing so large finite coordinates (e.g. `1e308`) never overflow.
        let mut cent_x = vec![0.0_f64; n_clusters];
        let mut cent_y = vec![0.0_f64; n_clusters];
        for i in 0..n {
            let c = vert_cluster[i] as usize;
            let inv = 1.0 / (cluster_sizes[c] as f64);
            cent_x[c] += fx[i] * inv;
            cent_y[c] += fy[i] * inv;
        }

        // Build flat CSR buckets over cluster members without nested Vec allocations.
        let mut offsets = vec![0usize; n_clusters + 1];
        for c in 0..n_clusters {
            offsets[c + 1] = offsets[c] + cluster_sizes[c];
        }
        let mut cursor = offsets[..n_clusters].to_vec();
        let mut members = vec![0usize; n];
        for (i, &c_u32) in vert_cluster.iter().enumerate() {
            let c = c_u32 as usize;
            members[cursor[c]] = i;
            cursor[c] += 1;
        }
        for c in 0..n_clusters {
            let rep = members[offsets[c]];
            if !cent_x[c].is_finite() {
                cent_x[c] = fx[rep];
            }
            if !cent_y[c].is_finite() {
                cent_y[c] = fy[rep];
            }
        }

        let mut clearance = ClearanceIndex::new(cent_x, cent_y, diag, self.config.clearance_index);
        let adaptive_radii = match self.config.margin_policy {
            ClearanceMarginPolicy::UniformFraction => None,
            ClearanceMarginPolicy::AdaptiveKnnPreserving { safety_eps } => {
                let (radii, conflicts) = compute_adaptive_radii(
                    n_clusters,
                    &offsets,
                    &mut clearance,
                    diag,
                    self.config.r_cap_rel,
                    self.config.min_pair_rel,
                    safety_eps,
                )?;
                self.last_min_pair_conflict_count = conflicts;
                Some(radii)
            }
            ClearanceMarginPolicy::AsymmetricPolytope {
                safety_eps,
                geometry_tight,
            } => {
                let (radii, conflicts) = compute_asymmetric_polytope_radii(
                    n_clusters,
                    &offsets,
                    &mut clearance,
                    diag,
                    self.config.r_cap_rel,
                    self.config.min_pair_rel,
                    safety_eps,
                    geometry_tight,
                    self.config.placement_policy,
                )?;
                self.last_min_pair_conflict_count = conflicts;
                Some(radii)
            }
        };

        let mut moved = 0usize;
        let mut sort_keys: Vec<(f64, f64, usize)> = Vec::new();
        let (xs_mut, ys_mut) = layout.xy_mut();
        for c in 0..n_clusters {
            let start = offsets[c];
            let end = offsets[c + 1];
            let m = end - start;
            if m < 2 {
                continue;
            }
            let cx = clearance.cent_x_at(c);
            let cy = clearance.cent_y_at(c);
            let r_max = if let Some(ref radii) = adaptive_radii {
                radii[c]
            } else {
                let d_clear = clearance.nearest_clearance(c)?;
                let r_need = self.config.min_pair_rel * diag * (m as f64).sqrt() / 1.5;
                (self.config.r_cap_rel * diag).min((self.config.r_frac * d_clear).max(r_need))
            };

            if self.config.placement_policy == ClusterPlacementPolicy::VogelVertexOrder {
                sort_keys.clear();
                sort_keys.reserve(m);
                for &vid in &members[start..end] {
                    let dx = fx[vid] - cx;
                    let dy = fy[vid] - cy;
                    sort_keys.push((dy.atan2(dx), dx * dx + dy * dy, vid));
                }
                sort_keys.sort_unstable_by(|a, b| {
                    a.0.total_cmp(&b.0)
                        .then_with(|| a.1.total_cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                for (dst, &(_, _, vid)) in members[start..end].iter_mut().zip(sort_keys.iter()) {
                    *dst = vid;
                }

                let inv_m = 1.0 / (m as f64);
                for (k, &vid) in members[start..end].iter().enumerate() {
                    let theta = (k as f64) * GOLDEN_ANGLE;
                    let r = r_max * (((k as f64) + 0.5) * inv_m).sqrt();
                    xs_mut[vid] = clamp_finite_scalar((cx + r * theta.cos()) * coord_scale);
                    ys_mut[vid] = clamp_finite_scalar((cy + r * theta.sin()) * coord_scale);
                }
            } else {
                let g = graph.ok_or_else(|| {
                    CoreError::invalid_input(
                        "non-default ClusterPlacementPolicy requires TwinDeclutterer::apply_with_graph",
                    )
                })?;
                compute_cluster_targets_with_graph(
                    self.config.placement_policy,
                    g,
                    &members[start..end],
                    &fx,
                    &fy,
                    cx,
                    cy,
                    r_max,
                    self.config.min_pair_rel,
                    diag,
                    ext_scratch,
                    target_buf,
                )?;
                for &(vid, tx, ty) in target_buf.iter() {
                    xs_mut[vid] = clamp_finite_scalar(tx * coord_scale);
                    ys_mut[vid] = clamp_finite_scalar(ty * coord_scale);
                }
            }
            moved += m;
        }

        self.last_pass_count += 1;
        Ok((false, moved))
    }
}

impl<S: Scalar> LayoutTransform for TwinDeclutterer<S> {
    type Target = Layout2d<S>;

    fn apply(&mut self, target: &mut Self::Target) -> CoreResult<()> {
        target.validate_finite()?;
        if self.config.placement_policy != ClusterPlacementPolicy::VogelVertexOrder {
            return Err(CoreError::invalid_input(
                "ClusterPlacementPolicy requiring external neighbor angles cannot run via LayoutTransform::apply; call TwinDeclutterer::apply_with_graph",
            ));
        }
        self.apply_inner::<()>(target, None)
    }
}
