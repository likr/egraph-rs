use egraph_core::{CoreResult, Scalar};
use egraph_spatial_trees::RectangleOverlapSweep;

use super::config::{ForbidVariant, SgdPairItem};
use super::solver::ForbidOverlapRemoval;

impl<S: Scalar> ForbidOverlapRemoval<S> {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn overlap_target_and_weight(
        &self,
        ui: usize,
        vi: usize,
        dx: f64,
        dy: f64,
        sep_eps: f64,
        l_ref: f64,
        tiny_tol: f64,
        k: f64,
    ) -> (f64, f64) {
        let req_x = self.eff_hw_f64[ui] + self.eff_hw_f64[vi];
        let req_y = self.eff_hh_f64[ui] + self.eff_hh_f64[vi];
        let norm = dx.hypot(dy);
        let (ux, uy) = if norm > tiny_tol && norm.is_finite() {
            (dx / norm, dy / norm)
        } else {
            let angle = ((ui as u32).wrapping_mul(2_654_435_761)
                ^ (vi as u32).wrapping_mul(2_246_822_519)) as f64
                * 1e-6;
            let (sin_a, cos_a) = angle.sin_cos();
            (cos_a, sin_a)
        };
        // Circumscribed elliptical clearance along direction (ux, uy) avoids Theta(A^2)
        // diagonal area explosion on elongated rectangles while enclosing the Minkowski box.
        let ellip_denom = if req_x > 0.0 && req_y > 0.0 {
            (ux / req_x).hypot(uy / req_y)
        } else {
            0.0
        };
        let d_ellip = if ellip_denom > 0.0 && ellip_denom.is_finite() {
            std::f64::consts::SQRT_2 * sep_eps / ellip_denom
        } else {
            (req_x * sep_eps).hypot(req_y * sep_eps)
        };
        let d_ov = d_ellip.max(self.config.min_target_dist);
        // Keep overlap weights dimensionally consistent (length^-2) with original weights
        // for any exponent k so uniform coordinate+extent scaling remains invariant.
        let w_ov = if (k - 1.0).abs() == 0.0 {
            1.0 / (d_ov * d_ov)
        } else {
            (d_ov / l_ref).powf(2.0 - 2.0 * k) / (d_ov * d_ov)
        };
        (d_ov, w_ov)
    }

    pub(super) fn sgd2_stress_opt(&mut self) -> CoreResult<()> {
        let n = self.num_nodes;
        let t_max = self.config.sgd_iterations;
        if n <= 1 || t_max == 0 {
            return Ok(());
        }

        let k = self.config.overlap_weight_k;
        let sep_eps = 1.0 + 1e-6_f64.max(16.0 * S::EPSILON.to_f64());

        let l_ref = {
            let mut sum_ext = 0.0_f64;
            for i in 0..n {
                sum_ext += self.eff_hw_f64[i] + self.eff_hh_f64[i];
            }
            let mean_ext = sum_ext / (2.0 * (n as f64));
            if mean_ext.is_finite() && mean_ext > 0.0 {
                mean_ext
            } else {
                let mut min_x = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for i in 0..n {
                    min_x = min_x.min(self.orig_x[i]);
                    max_x = max_x.max(self.orig_x[i]);
                    min_y = min_y.min(self.orig_y[i]);
                    max_y = max_y.max(self.orig_y[i]);
                }
                let diag = (max_x - min_x).hypot(max_y - min_y);
                if diag.is_finite() && diag > 0.0 {
                    diag
                } else {
                    1.0
                }
            }
        };
        let tiny_tol = 1e-12 * l_ref;

        for t in 0..t_max {
            // Recompute active overlapping pairs O(X') at the start of each SGD2 iteration.
            let raw_overlaps = RectangleOverlapSweep::find_layout_overlaps(
                &self.work_layout,
                &self.eff_hw_f64,
                &self.eff_hh_f64,
            )?;
            self.active_overlaps.clear();
            self.active_overlaps
                .extend(raw_overlaps.into_iter().map(|(u, v)| (u as u32, v as u32)));

            self.sgd_pairs.clear();
            let mut w_min = f64::INFINITY;
            let mut w_max = 0.0_f64;

            if matches!(self.config.variant, ForbidVariant::SparseForbid) {
                // Merge sorted `base_pairs` and sorted `active_overlaps` cleanly.
                let mut bi = 0usize;
                let mut oi = 0usize;
                while bi < self.base_pairs.len() || oi < self.active_overlaps.len() {
                    let (u, v, is_ov) = if oi >= self.active_overlaps.len() {
                        let p = self.base_pairs[bi];
                        bi += 1;
                        (p.0, p.1, false)
                    } else if bi >= self.base_pairs.len() {
                        let p = self.active_overlaps[oi];
                        oi += 1;
                        (p.0, p.1, true)
                    } else {
                        let pb = self.base_pairs[bi];
                        let po = self.active_overlaps[oi];
                        match pb.cmp(&po) {
                            std::cmp::Ordering::Less => {
                                bi += 1;
                                (pb.0, pb.1, false)
                            }
                            std::cmp::Ordering::Greater => {
                                oi += 1;
                                (po.0, po.1, true)
                            }
                            std::cmp::Ordering::Equal => {
                                bi += 1;
                                oi += 1;
                                (po.0, po.1, true)
                            }
                        }
                    };
                    let ui = u as usize;
                    let vi = v as usize;
                    let (d, w) = if is_ov {
                        let wx_s = self.work_layout.x();
                        let wy_s = self.work_layout.y();
                        self.overlap_target_and_weight(
                            ui,
                            vi,
                            wx_s[ui] - wx_s[vi],
                            wy_s[ui] - wy_s[vi],
                            sep_eps,
                            l_ref,
                            tiny_tol,
                            k,
                        )
                    } else {
                        let dx = self.orig_x[ui] - self.orig_x[vi];
                        let dy = self.orig_y[ui] - self.orig_y[vi];
                        let d_orig = (dx.hypot(dy) * self.cur_scale).max(self.config.min_edge_dist);
                        let w_orig = 1.0 / (d_orig * d_orig);
                        (d_orig, w_orig)
                    };
                    if w.is_finite() && w > 0.0 {
                        w_min = w_min.min(w);
                        w_max = w_max.max(w);
                        self.sgd_pairs.push(SgdPairItem {
                            u,
                            v,
                            d,
                            w,
                            is_overlap: is_ov,
                        });
                    }
                }
            } else {
                // Full all-pairs (`Forbid` / `ForbidPrime`): linear merge with sorted `active_overlaps`.
                let mut oi = 0usize;
                for &(u, v) in &self.base_pairs {
                    while oi < self.active_overlaps.len() && self.active_overlaps[oi] < (u, v) {
                        oi += 1;
                    }
                    let is_ov =
                        oi < self.active_overlaps.len() && self.active_overlaps[oi] == (u, v);
                    if is_ov {
                        oi += 1;
                    }
                    let ui = u as usize;
                    let vi = v as usize;
                    let (d, w) = if is_ov {
                        let wx_s = self.work_layout.x();
                        let wy_s = self.work_layout.y();
                        self.overlap_target_and_weight(
                            ui,
                            vi,
                            wx_s[ui] - wx_s[vi],
                            wy_s[ui] - wy_s[vi],
                            sep_eps,
                            l_ref,
                            tiny_tol,
                            k,
                        )
                    } else {
                        let dx = self.orig_x[ui] - self.orig_x[vi];
                        let dy = self.orig_y[ui] - self.orig_y[vi];
                        let d_orig = (dx.hypot(dy) * self.cur_scale).max(self.config.min_edge_dist);
                        let w_orig = 1.0 / (d_orig * d_orig);
                        (d_orig, w_orig)
                    };
                    if w.is_finite() && w > 0.0 {
                        w_min = w_min.min(w);
                        w_max = w_max.max(w);
                        self.sgd_pairs.push(SgdPairItem {
                            u,
                            v,
                            d,
                            w,
                            is_overlap: is_ov,
                        });
                    }
                }
            }

            if self.sgd_pairs.is_empty() || !w_min.is_finite() || w_max <= 0.0 {
                break;
            }

            let eta_max = 1.0 / w_min;
            let eta_min = (self.config.sgd2_eps / w_max).min(eta_max);
            let eta = if t_max <= 1 || eta_max <= eta_min {
                eta_max
            } else {
                let b = (eta_max / eta_min).ln() / ((t_max - 1) as f64);
                eta_max * (-b * (t as f64)).exp()
            };

            self.rng.shuffle(&mut self.sgd_pairs);

            let (wx, wy) = self.work_layout.xy_mut();
            let mut max_move = 0.0_f64;
            for item in &self.sgd_pairs {
                let mu = (eta * item.w).min(1.0);
                if !mu.is_finite() || mu <= 0.0 {
                    continue;
                }
                let i = item.u as usize;
                let j = item.v as usize;
                let dx = wx[i] - wx[j];
                let dy = wy[i] - wy[j];
                let norm = dx.hypot(dy);
                if norm <= tiny_tol || !norm.is_finite() {
                    if item.is_overlap {
                        let angle = ((item.u.wrapping_mul(2_654_435_761)
                            ^ item.v.wrapping_mul(2_246_822_519))
                            as f64)
                            * 1e-6;
                        let (sin_a, cos_a) = angle.sin_cos();
                        let step = 0.5 * item.d * mu;
                        let mx = step * cos_a;
                        let my = step * sin_a;
                        wx[i] -= mx;
                        wy[i] -= my;
                        wx[j] += mx;
                        wy[j] += my;
                        max_move = max_move.max(step);
                    }
                    continue;
                }
                let coeff = 0.5 * (norm - item.d) / norm * mu;
                let mx = dx * coeff;
                let my = dy * coeff;
                if mx.is_finite() && my.is_finite() {
                    wx[i] -= mx;
                    wy[i] -= my;
                    wx[j] += mx;
                    wy[j] += my;
                    max_move = max_move.max(mx.abs().max(my.abs()));
                }
            }

            if max_move <= tiny_tol {
                break;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests_t49_forbid {
    use egraph_core::{IterativeSolver, Layout2d, NodeExtents2d, SolverStatus};
    use egraph_spatial_trees::RectangleOverlapSweep;

    use crate::forbid::{ForbidConfig, ForbidOverlapRemoval, ForbidVariant};

    #[test]
    fn forbid_elongated_vertical_stack_avoids_quadratic_area_inflation() {
        let n = 12usize;
        let aspect = 20.0_f64;
        let hh = vec![0.5_f64; n];
        let hw = vec![0.5_f64 * aspect; n];
        let xs = vec![0.0_f64; n];
        let ys: Vec<f64> = (0..n).map(|i| (i as f64) * 0.2).collect();
        let ext = NodeExtents2d::new(&hw, &hh).unwrap();

        let cfg = ForbidConfig::new()
            .with_variant(ForbidVariant::ForbidPrime)
            .with_max_scale_iters(20)
            .with_sgd_iterations(30)
            .with_seed(42);
        let mut layout = Layout2d::from_xy(xs, ys).unwrap();
        let mut solver = ForbidOverlapRemoval::new(ext, cfg).unwrap();
        assert_eq!(solver.run(&mut layout).unwrap(), SolverStatus::Converged);
        assert!(!RectangleOverlapSweep::has_layout_overlaps(&layout, &hw, &hh).unwrap());

        let min_x = layout
            .x()
            .iter()
            .enumerate()
            .map(|(i, &x)| x - hw[i])
            .fold(f64::INFINITY, f64::min);
        let max_x = layout
            .x()
            .iter()
            .enumerate()
            .map(|(i, &x)| x + hw[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let min_y = layout
            .y()
            .iter()
            .enumerate()
            .map(|(i, &y)| y - hh[i])
            .fold(f64::INFINITY, f64::min);
        let max_y = layout
            .y()
            .iter()
            .enumerate()
            .map(|(i, &y)| y + hh[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let area = (max_x - min_x) * (max_y - min_y);
        let optimal_area = (n as f64) * (2.0 * hw[0]) * (2.0 * hh[0]);
        assert!(
            area < optimal_area * 4.0,
            "expected O(A) bounding area without A^2 inflation: area={area}, opt={optimal_area}"
        );
    }

    #[test]
    fn forbid_scale_invariance_under_non_unit_k() {
        let ext_base = NodeExtents2d::new(&[1.0_f64, 1.0, 0.5], &[0.5_f64, 0.5, 0.5]).unwrap();
        let cfg = ForbidConfig::new().with_overlap_weight_k(2.5);
        let s1 = ForbidOverlapRemoval::new(ext_base, cfg.clone()).unwrap();
        let (d1, w1) = s1.overlap_target_and_weight(0, 1, 0.0, 0.5, 1.0 + 1e-6, 0.75, 1e-12, 2.5);

        let scale = 100.0_f64;
        let hw_s = [1.0 * scale, 1.0 * scale, 0.5 * scale];
        let hh_s = [0.5 * scale, 0.5 * scale, 0.5 * scale];
        let ext_s = NodeExtents2d::new(&hw_s, &hh_s).unwrap();
        let s2 = ForbidOverlapRemoval::new(ext_s, cfg).unwrap();
        let (d2, w2) = s2.overlap_target_and_weight(
            0,
            1,
            0.0,
            0.5 * scale,
            1.0 + 1e-6,
            0.75 * scale,
            1e-12 * scale,
            2.5,
        );

        assert!((d2 / d1 - scale).abs() < 1e-12);
        // Weight must scale strictly as scale^-2 to match original-distance weights.
        assert!((w2 / w1 - 1.0 / (scale * scale)).abs() < 1e-12);
    }
}
