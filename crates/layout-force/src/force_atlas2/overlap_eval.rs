use egraph_core::{CoreError, CoreResult, ForceBufferMut};

use super::overlap_quadtree::OverlapQuadtree;

impl OverlapQuadtree {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn accumulate_repulsion(
        &mut self,
        xs: &[f64],
        ys: &[f64],
        masses: &[f64],
        radii: &[f64],
        theta: f64,
        scaling_ratio: f64,
        seed: u64,
        iter: usize,
        mut forces: ForceBufferMut<'_>,
    ) -> CoreResult<()> {
        let n = xs.len();
        forces.validate_shape(n, 2, "OverlapQuadtree::accumulate_repulsion")?;
        if n < 2 || self.nodes.is_empty() {
            return Ok(());
        }
        let needed = Self::checked_depth_stack_len(self.max_depth)?;
        self.try_reserve_traversal_stack(needed)?;
        let theta_sq = theta * theta;
        let dprime_min = self.dprime_min;
        let repulsion_k = self.repulsion_k;

        for i in 0..n {
            let x = xs[i];
            let y = ys[i];
            let mi = masses[i];
            let ri = radii[i];
            self.traversal_stack.clear();
            self.traversal_stack.push(0);
            let mut fx = 0.0_f64;
            let mut fy = 0.0_f64;

            while let Some(node_idx) = self.traversal_stack.pop() {
                let node = &self.nodes[node_idx as usize];
                if node.count == 0 || node.total_mass == 0.0 {
                    continue;
                }

                if node.first_child == u32::MAX {
                    let mut p = node.leaf_head;
                    while p != u32::MAX {
                        let other = p as usize;
                        if other != i {
                            let (px, py) = overlap_repulsion_pair(
                                x - xs[other],
                                y - ys[other],
                                mi,
                                masses[other],
                                ri + radii[other],
                                scaling_ratio,
                                dprime_min,
                                repulsion_k,
                                seed,
                                iter,
                                i,
                                other,
                            );
                            fx += px;
                            fy += py;
                        }
                        p = self.next_in_leaf[other];
                    }
                    continue;
                }

                let dx = x - node.com_x;
                let dy = y - node.com_y;
                let dist_sq = dx * dx + dy * dy;
                let max_dim = node.width.max(node.height);
                if theta > 0.0 && (max_dim * max_dim) < theta_sq * dist_sq {
                    let d = dist_sq.sqrt();
                    let min_sep = 2.0 * (ri + node.max_radius);
                    if d > min_sep && d > 1e-12 {
                        let d_prime = (d - ri - node.avg_radius).max(dprime_min);
                        let mult = (scaling_ratio * mi * node.total_mass) / (d * d_prime);
                        fx += mult * dx;
                        fy += mult * dy;
                        continue;
                    }
                }
                let base = node.first_child;
                for c in 0..4 {
                    let child = base + c;
                    if self.nodes[child as usize].count > 0 {
                        self.traversal_stack.push(child);
                    }
                }
            }

            match &mut forces {
                ForceBufferMut::Soa2d {
                    x: out_fx,
                    y: out_fy,
                } => {
                    out_fx[i] += fx;
                    out_fy[i] += fy;
                }
                ForceBufferMut::Interleaved { values, .. } => {
                    values[2 * i] += fx;
                    values[2 * i + 1] += fy;
                }
                _ => {
                    return Err(CoreError::invalid_input(
                        "OverlapQuadtree expects 2D force buffer",
                    ));
                }
            }
        }
        Ok(())
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn overlap_repulsion_pair(
    dx: f64,
    dy: f64,
    mi: f64,
    mj: f64,
    r_sum: f64,
    scaling_ratio: f64,
    dprime_min: f64,
    repulsion_k: f64,
    seed: u64,
    iter: usize,
    i: usize,
    j: usize,
) -> (f64, f64) {
    let d = dx.hypot(dy);
    let d_prime = d - r_sum;
    if d_prime > 0.0 {
        let d_prime_safe = d_prime.max(dprime_min);
        let mult = (scaling_ratio * mi * mj) / (d * d_prime_safe);
        (mult * dx, mult * dy)
    } else if d_prime < 0.0 {
        let (ux, uy) = if d > 1e-12 {
            (dx / d, dy / d)
        } else {
            deterministic_pair_unit_vector(seed, iter, i, j)
        };
        let mag = repulsion_k * mi * mj;
        (mag * ux, mag * uy)
    } else {
        (0.0, 0.0)
    }
}

#[inline]
fn deterministic_pair_unit_vector(seed: u64, iter: usize, i: usize, j: usize) -> (f64, f64) {
    let (a, b) = if i <= j {
        (i as u64, j as u64)
    } else {
        (j as u64, i as u64)
    };
    let mut z = seed
        .wrapping_add((iter as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(a.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(b.wrapping_mul(0x94D0_49BB_1331_11EB));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let angle = u * std::f64::consts::TAU;
    let sign = if i <= j { 1.0 } else { -1.0 };
    (sign * angle.cos(), sign * angle.sin())
}
