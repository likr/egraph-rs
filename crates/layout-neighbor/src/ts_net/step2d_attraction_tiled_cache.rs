use egraph_neighborhood::RowNormalized12HopAffinities;

use super::step2d_attraction_tiled_build::{
    TILE_B, VTile, bfs_locality_perm, build_vtiles, normalize_row_scale_into,
    permute_row_scale_f64_into,
};

#[derive(Debug, Clone)]
pub(super) enum FactorizedScratch {
    F64 {
        p_r1: Vec<f64>,
        p_r2: Vec<f64>,
        p_xyr: Vec<[f64; 3]>,
        p_attr: Vec<[f64; 2]>,
        t_attr: Vec<[f64; 2]>,
    },
    F32 {
        p_r1: Vec<f32>,
        r_norm1: f64,
        p_r2: Vec<f32>,
        r_norm2: f64,
        p_xyr: Vec<[f32; 4]>,
        p_attr: Vec<[f32; 2]>,
        t_attr: Vec<[f32; 2]>,
    },
}

/// Cache-blocked, BFS-permuted, `v`-tiled exact 1+2-hop attraction cache for
/// [`RowNormalized12HopAffinities`].
#[derive(Debug, Clone)]
pub(super) struct Factorized2dCache {
    pub(super) perm: Vec<u32>,
    pub(super) inv_perm: Vec<u32>,
    pub(super) permuted_order: bool,
    pub(super) tiles_1hop: Vec<VTile>,
    pub(super) tiles_2hop_coarse: Vec<VTile>,
    pub(super) tiles_2hop_fine: Vec<VTile>,
    pub(super) has_coarse: bool,
    pub(super) has_nonzero_r2: bool,
    pub(super) cached_stage_key: Option<(u64, (u8, u64), bool)>,
    pub(super) scratch: FactorizedScratch,
}

impl Factorized2dCache {
    pub(super) fn build(
        aff: &RowNormalized12HopAffinities,
        active_r1: &[f64],
        active_r2: &[f64],
        is_f32: bool,
    ) -> Self {
        let n = aff.num_nodes();
        let (perm, inv_perm) = bfs_locality_perm(n, aff.u1(), aff.v1());
        let tiles_1hop = build_vtiles(n, aff.u1(), aff.v1(), &perm);

        let (has_coarse, tiles_2hop_coarse, tiles_2hop_fine) =
            if let Some(split) = aff.coarse_2hop_len() {
                let tc = build_vtiles(n, &aff.u2()[..split], &aff.v2()[..split], &perm);
                let tf = build_vtiles(n, &aff.u2()[split..], &aff.v2()[split..], &perm);
                (true, tc, tf)
            } else {
                let tf = build_vtiles(n, aff.u2(), aff.v2(), &perm);
                (false, Vec::new(), tf)
            };

        let scratch = if is_f32 {
            let t_attr = if cfg!(target_arch = "aarch64") && n <= TILE_B {
                Vec::new()
            } else {
                vec![[0.0_f32; 2]; TILE_B.min(n)]
            };
            FactorizedScratch::F32 {
                p_r1: vec![0.0_f32; n],
                r_norm1: 1.0,
                p_r2: vec![0.0_f32; n],
                r_norm2: 1.0,
                p_xyr: vec![[0.0_f32; 4]; n],
                p_attr: vec![[0.0_f32; 2]; n],
                t_attr,
            }
        } else {
            FactorizedScratch::F64 {
                p_r1: vec![0.0_f64; n],
                p_r2: vec![0.0_f64; n],
                p_xyr: vec![[0.0_f64; 3]; n],
                p_attr: vec![[0.0_f64; 2]; n],
                t_attr: if n <= TILE_B {
                    Vec::new()
                } else {
                    vec![[0.0_f64; 2]; TILE_B]
                },
            }
        };

        let mut cache = Self {
            perm,
            inv_perm,
            permuted_order: false,
            tiles_1hop,
            tiles_2hop_coarse,
            tiles_2hop_fine,
            has_coarse,
            has_nonzero_r2: false,
            cached_stage_key: None,
            scratch,
        };
        cache.refresh_row_scales(active_r1, active_r2);
        cache
    }

    pub(super) fn refresh_row_scales(&mut self, r1: &[f64], r2: &[f64]) {
        self.has_nonzero_r2 = r2.iter().any(|&v| v > 0.0);
        self.cached_stage_key = None;
        match &mut self.scratch {
            FactorizedScratch::F64 { p_r1, p_r2, .. } => {
                permute_row_scale_f64_into(r1, &self.inv_perm, p_r1);
                permute_row_scale_f64_into(r2, &self.inv_perm, p_r2);
            }
            FactorizedScratch::F32 {
                p_r1,
                r_norm1,
                p_r2,
                r_norm2,
                ..
            } => {
                *r_norm1 = normalize_row_scale_into(r1, &self.inv_perm, p_r1);
                *r_norm2 = normalize_row_scale_into(r2, &self.inv_perm, p_r2);
            }
        }
    }

    #[inline]
    pub(super) fn p_attr_f32(&self) -> Option<&[[f32; 2]]> {
        match &self.scratch {
            FactorizedScratch::F32 { p_attr, .. } => Some(p_attr),
            FactorizedScratch::F64 { .. } => None,
        }
    }
}
