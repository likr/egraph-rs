use egraph_core::{CoreError, CoreResult, Graph, Layout2d, Scalar};

use super::super::adaptive::{
    ExternalAngleScratch, GOLDEN_ANGLE, compute_cluster_targets_with_graph,
};
use super::super::clearance::ClearanceIndex;
use super::super::config::{ClusterPlacementPolicy, TwinDeclutterConfig};
use super::super::polytope::actual_ring_min_chord;

#[inline]
pub(super) fn clamp_finite_scalar<S: Scalar>(val: f64) -> S {
    let max_abs = if std::mem::size_of::<S>() == 4 {
        f64::from(f32::MAX)
    } else {
        f64::MAX
    };
    S::from_f64(val.clamp(-max_abs, max_abs))
}

pub(super) struct UnionFind {
    parent: Vec<u32>,
    size: Vec<u32>,
}

impl UnionFind {
    pub(super) fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            size: vec![1; n],
        }
    }

    pub(super) fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] as usize != x {
            let p = self.parent[x] as usize;
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    pub(super) fn union(&mut self, a: usize, b: usize) {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_ring_direct_etas<W>(
    graph: Option<&Graph<W>>,
    n_clusters: usize,
    offsets: &[usize],
    members: &[usize],
    vert_cluster: &[u32],
    fx: &[f64],
    fy: &[f64],
    clearance: &ClearanceIndex,
) -> CoreResult<Vec<f64>> {
    let g = graph.ok_or_else(|| {
        CoreError::invalid_input(
            "non-default ClusterPlacementPolicy requires TwinDeclutterer::apply_with_graph",
        )
    })?;
    let mut etas = vec![0.0_f64; n_clusters];
    let mut angles = Vec::new();
    for c in 0..n_clusters {
        let start = offsets[c];
        let end = offsets[c + 1];
        if end - start < 2 {
            continue;
        }
        let cx = clearance.cent_x_at(c);
        let cy = clearance.cent_y_at(c);
        angles.clear();
        let mut valid = true;
        for &vid in &members[start..end] {
            let mut wx = 0.0_f64;
            let mut wy = 0.0_f64;
            let mut ext_count = 0usize;
            for &nb in g.neighbors(vid) {
                let ni = nb as usize;
                if vert_cluster[ni] as usize != c {
                    wx += fx[ni] - cx;
                    wy += fy[ni] - cy;
                    ext_count += 1;
                }
            }
            let norm = wx.hypot(wy);
            if ext_count == 0 || norm <= 1e-15 || !norm.is_finite() {
                valid = false;
                break;
            }
            angles.push(wy.atan2(wx).rem_euclid(std::f64::consts::TAU));
        }
        if valid {
            etas[c] = actual_ring_min_chord(&angles);
        }
    }
    Ok(etas)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_cluster_targets<S: Scalar, W>(
    config: &TwinDeclutterConfig,
    layout: &mut Layout2d<S>,
    graph: Option<&Graph<W>>,
    n_clusters: usize,
    offsets: &[usize],
    members: &mut [usize],
    fx: &[f64],
    fy: &[f64],
    clearance: &mut ClearanceIndex,
    adaptive_radii: Option<&[f64]>,
    diag: f64,
    coord_scale: f64,
    ext_scratch: &mut ExternalAngleScratch,
    target_buf: &mut Vec<(usize, f64, f64)>,
) -> CoreResult<usize> {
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
        let r_max = if let Some(radii) = adaptive_radii {
            radii[c]
        } else {
            let d_clear = clearance.nearest_clearance(c)?;
            let r_need = config.min_pair_rel * diag * (m as f64).sqrt() / 1.5;
            (config.r_cap_rel * diag).min((config.r_frac * d_clear).max(r_need))
        };

        if config.placement_policy == ClusterPlacementPolicy::VogelVertexOrder {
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
                config.placement_policy,
                g,
                &members[start..end],
                fx,
                fy,
                cx,
                cy,
                r_max,
                config.min_pair_rel,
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
    Ok(moved)
}
