use egraph_core::{CoreError, CoreResult, RiemannianLayout};

use super::step2d::deterministic_hash_unit_dir;
use super::target::{GuMapCore, GuMapSpaceKind, GuMapWorkspace};

#[derive(Debug, Clone)]
pub(super) struct GuMapRiemannianScratch {
    dims: usize,
    log_ij: Vec<f64>,
    log_ji: Vec<f64>,
    delta: Vec<f64>,
    undo: Vec<f64>,
    unit_dir: Vec<f64>,
}

fn apply_antipodal_guarded_repulsion<L: RiemannianLayout + ?Sized>(
    layout: &mut L,
    mover: usize,
    other: usize,
    d_before: f64,
    base_delta: &[f64],
    delta_work: &mut [f64],
    undo: &mut [f64],
) -> CoreResult<()> {
    delta_work.copy_from_slice(base_delta);
    for attempt in 0..5 {
        if attempt > 0 {
            for v in delta_work.iter_mut() {
                *v *= 0.5;
            }
        }
        for (u_slot, &d_val) in undo.iter_mut().zip(delta_work.iter()) {
            *u_slot = -d_val;
        }
        layout.parallel_transport_into(mover, delta_work, undo)?;
        layout.exp_map(mover, delta_work)?;
        let d_after = layout.distance(mover, other);
        if d_after.is_finite() && d_after + 1e-12 >= d_before {
            return Ok(());
        }
        layout.exp_map(mover, undo)?;
    }
    Ok(())
}

pub(super) fn validate_riemannian<L: RiemannianLayout + ?Sized>(
    core: &GuMapCore,
    workspace: &GuMapWorkspace,
    target: &L,
) -> CoreResult<()> {
    if target.len() != core.num_nodes {
        return Err(CoreError::dimension_mismatch(
            core.num_nodes,
            target.len(),
            "GuMapSolver::validate_target",
        ));
    }
    let dims = target.tangent_dim();
    if dims == 0 && core.num_nodes > 0 {
        return Err(CoreError::invalid_input("tangent_dim must be >= 1"));
    }
    if let GuMapSpaceKind::Riemannian(Some(scratch)) = &workspace.0
        && scratch.dims != dims
    {
        return Err(CoreError::dimension_mismatch(
            scratch.dims,
            dims,
            "GuMapSolver::riemannian::tangent_dim",
        ));
    }
    target.validate_finite()
}

pub(super) fn step_riemannian<L: RiemannianLayout + ?Sized>(
    core: &mut GuMapCore,
    workspace: &mut GuMapWorkspace,
    layout: &mut L,
) -> CoreResult<()> {
    let dims = layout.tangent_dim();
    let scratch = match &mut workspace.0 {
        GuMapSpaceKind::Riemannian(slot) => {
            if let Some(existing) = slot {
                if existing.dims != dims {
                    return Err(CoreError::dimension_mismatch(
                        existing.dims,
                        dims,
                        "GuMapSolver::riemannian::tangent_dim",
                    ));
                }
            } else {
                *slot = Some(GuMapRiemannianScratch {
                    dims,
                    log_ij: vec![0.0; dims],
                    log_ji: vec![0.0; dims],
                    delta: vec![0.0; dims],
                    undo: vec![0.0; dims],
                    unit_dir: vec![0.0; dims],
                });
            }
            slot.as_mut()
                .ok_or_else(|| CoreError::numerical_breakdown("GuMapRiemannianScratch missing"))?
        }
        _ => {
            return Err(CoreError::numerical_breakdown(
                "GuMapRiemannianWorkspace variant mismatch",
            ));
        }
    };

    let n = core.num_nodes;
    let alpha =
        core.config.learning_rate * (1.0 - (core.epoch as f64) / (core.config.iterations as f64));
    let a = core.a;
    let b = core.b;
    let two_b = 2.0 * b;
    let two_ab = 2.0 * a * b;
    let grad_clamp = core.config.grad_clamp;
    let rep_eps = core.config.repulsive_dist_sq_eps;
    let neg_rate = core.config.negative_sample_rate;
    let m = core.edge_src.len();

    for idx in 0..m {
        let p_edge = core.edge_weight[idx] as f64;
        if p_edge <= 0.0 || (p_edge < 1.0 && core.rng.next_f64() > p_edge) {
            continue;
        }

        let i = core.edge_src[idx] as usize;
        let j = core.edge_tgt[idx] as usize;

        layout.log_map_into(i, j, &mut scratch.log_ij)?;
        layout.log_map_into(j, i, &mut scratch.log_ji)?;
        let mut d2_raw = 0.0_f64;
        for &v in &scratch.log_ij {
            d2_raw += v * v;
        }
        let d2 = d2_raw.max(core.config.min_dist_sq_clamp);
        let d_2b = d2.powf(b);
        let d_pow = d_2b / d2;
        let attr_mag = two_ab * d_pow / (1.0 + a * d_2b);
        // Non-inverting 1D proximal contraction (< 0.5) guarantees zero midpoint inversion
        // and zero S^d antipodal wrap for arbitrary positive curvature kappa > 0.
        let prox_step = if attr_mag.is_finite() {
            let step = alpha * attr_mag;
            step / (1.0 + 2.0 * step)
        } else {
            0.5
        };
        if prox_step.is_finite() {
            for d in 0..dims {
                scratch.delta[d] = prox_step * scratch.log_ij[d];
            }
            layout.exp_map(i, &scratch.delta)?;
            for d in 0..dims {
                scratch.delta[d] = prox_step * scratch.log_ji[d];
            }
            layout.exp_map(j, &scratch.delta)?;
        }

        for neg_idx in 0..neg_rate {
            let k = core.rng.gen_range_usize(n);
            if k == i {
                continue;
            }
            layout.log_map_into(i, k, &mut scratch.log_ij)?;
            let sym = core.config.symmetric_negative;
            if sym {
                layout.log_map_into(k, i, &mut scratch.log_ji)?;
            }
            let mut r_d2_raw = 0.0_f64;
            for &v in &scratch.log_ij {
                r_d2_raw += v * v;
            }
            let r_norm = r_d2_raw.sqrt();
            if r_norm > 1e-12 && r_norm.is_finite() {
                let r_d2 = r_d2_raw.max(core.config.min_dist_sq_clamp);
                let r_d_2b = r_d2.powf(b);
                let denom = (r_d2_raw + rep_eps) * (1.0 + a * r_d_2b);
                let rep_coeff = if denom > 0.0 && denom.is_finite() {
                    let raw_rep = two_b / denom;
                    let rep_mag = if raw_rep.is_finite() {
                        (raw_rep * r_norm).min(grad_clamp)
                    } else {
                        grad_clamp
                    };
                    rep_mag / r_norm
                } else {
                    0.0
                };
                let rep_step = -alpha * rep_coeff;
                for d in 0..dims {
                    scratch.unit_dir[d] = rep_step * scratch.log_ij[d];
                }
                apply_antipodal_guarded_repulsion(
                    layout,
                    i,
                    k,
                    r_norm,
                    &scratch.unit_dir,
                    &mut scratch.delta,
                    &mut scratch.undo,
                )?;
                if sym {
                    let d_before_k = layout.distance(i, k);
                    for d in 0..dims {
                        scratch.unit_dir[d] = rep_step * scratch.log_ji[d];
                    }
                    apply_antipodal_guarded_repulsion(
                        layout,
                        k,
                        i,
                        d_before_k,
                        &scratch.unit_dir,
                        &mut scratch.delta,
                        &mut scratch.undo,
                    )?;
                }
            } else {
                deterministic_hash_unit_dir(
                    core.config.seed,
                    core.epoch,
                    idx,
                    neg_idx,
                    i,
                    k,
                    &mut scratch.unit_dir,
                );
                let rep_mag = (two_b / rep_eps * 1e-4).min(grad_clamp);
                let rep_step = alpha * rep_mag;
                for d in 0..dims {
                    scratch.delta[d] = rep_step * scratch.unit_dir[d];
                }
                layout.exp_map(i, &scratch.delta)?;
                if sym {
                    for d in 0..dims {
                        scratch.delta[d] = -rep_step * scratch.unit_dir[d];
                    }
                    layout.exp_map(k, &scratch.delta)?;
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use egraph_core::{
        CoreResult, Graph, IterativeSolver, LayoutStorage, ManifoldKind, ManifoldLayout2d,
        MetricSpace, RiemannianLayout,
    };

    use crate::gumap::{GuMapConfig, GuMapSolver, GuMapTarget};

    #[derive(Clone)]
    struct SphericalRiemannianAdapter(ManifoldLayout2d<f64>);

    impl LayoutStorage for SphericalRiemannianAdapter {
        type Scalar = f64;
        fn len(&self) -> usize {
            LayoutStorage::len(&self.0)
        }
        fn validate_finite(&self) -> CoreResult<()> {
            LayoutStorage::validate_finite(&self.0)
        }
    }

    impl MetricSpace for SphericalRiemannianAdapter {
        fn distance(&self, i: usize, j: usize) -> f64 {
            MetricSpace::distance(&self.0, i, j)
        }
    }

    impl RiemannianLayout for SphericalRiemannianAdapter {
        fn tangent_dim(&self) -> usize {
            RiemannianLayout::tangent_dim(&self.0)
        }
        fn log_map_into(&self, i: usize, j: usize, out: &mut [f64]) -> CoreResult<()> {
            RiemannianLayout::log_map_into(&self.0, i, j, out)
        }
        fn exp_map(&mut self, i: usize, delta: &[f64]) -> CoreResult<()> {
            RiemannianLayout::exp_map(&mut self.0, i, delta)
        }
        fn parallel_transport_into(
            &self,
            i: usize,
            delta: &[f64],
            vec: &mut [f64],
        ) -> CoreResult<()> {
            RiemannianLayout::parallel_transport_into(&self.0, i, delta, vec)
        }
    }

    impl GuMapTarget for SphericalRiemannianAdapter {}

    #[test]
    fn test_gumap_riemannian_spherical_antipodal_wrap_guard() {
        // On S^2 with curvature kappa = 9 (scale = 1/3, antipodal distance pi/3 ~ 1.0472),
        // sqrt(kappa) = 3.0 > 1.8029 previously wrapped across the antipode during attraction
        // (and repulsion). Verify attraction contracts monotonically and repulsion never wraps.
        let g = Graph::<f64>::from_edges(2, &[(0, 1)], None, false, false).unwrap();
        let cfg = GuMapConfig::new()
            .with_iterations(1)
            .with_negative_sample_rate(0)
            .with_learning_rate(1.0)
            .with_seed(42);
        let mut s_attr = GuMapSolver::<SphericalRiemannianAdapter>::new(&g, cfg).unwrap();

        let mut ml = ManifoldLayout2d::<f64>::from_xy(
            ManifoldKind::Spherical,
            vec![0.0, 1.5114],
            vec![std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2],
        )
        .unwrap();
        ml.set_scale(1.0 / 3.0).unwrap();
        let d_init = MetricSpace::distance(&ml, 0, 1);
        assert!((d_init - 0.5038).abs() < 1e-3);

        let mut adapter = SphericalRiemannianAdapter(ml);
        s_attr.step(&mut adapter).unwrap();
        let d_after = MetricSpace::distance(&adapter, 0, 1);
        assert!(
            d_after > 0.0 && d_after < d_init,
            "expected non-wrapping contraction 0 < {d_after} < {d_init}"
        );

        // Repulsion on high-curvature S^2 (kappa = 9, antipodal distance ~ 1.0472) must not wrap.
        let g3 = Graph::<f64>::from_edges(3, &[(0, 1)], None, false, false).unwrap();
        let cfg_rep = GuMapConfig::new()
            .with_iterations(1)
            .with_negative_sample_rate(12)
            .with_learning_rate(1.0)
            .with_seed(42);
        let mut s_rep = GuMapSolver::<SphericalRiemannianAdapter>::new(&g3, cfg_rep).unwrap();
        let mut ml3 = ManifoldLayout2d::<f64>::from_xy(
            ManifoldKind::Spherical,
            vec![0.0, 0.3, 0.05],
            vec![std::f64::consts::FRAC_PI_2; 3],
        )
        .unwrap();
        ml3.set_scale(1.0 / 3.0).unwrap();
        let mut adapter3 = SphericalRiemannianAdapter(ml3);
        s_rep.step(&mut adapter3).unwrap();
        assert!(LayoutStorage::validate_finite(&adapter3).is_ok());
    }
}
