use super::edge_shard::{TwoHopShardOrdering, build_sharded_vtiles};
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

type ShardKey = (usize, TwoHopShardOrdering);
type StageCacheKey = (u64, (u8, u64), usize, Option<ShardKey>);

/// Cache-blocked, BFS-permuted, `v`-tiled exact 1+2-hop attraction cache.
#[derive(Debug, Clone)]
pub(super) struct Factorized2dCache {
    pub(super) perm: Vec<u32>,
    pub(super) inv_perm: Vec<u32>,
    pub(super) permuted_order: bool,
    pub(super) tiles_1hop: Vec<VTile>,
    pub(super) tiles_2hop: Vec<VTile>,
    pub(super) tiles_2hop_shards: Vec<Vec<VTile>>,
    pub(super) cached_u2_len: usize,
    pub(super) cached_shard_key: Option<ShardKey>,
    pub(super) cached_shard_u2_len: usize,
    pub(super) has_nonzero_r2: bool,
    pub(super) cached_stage_key: Option<StageCacheKey>,
    pub(super) last_epoch: u64,
    pub(super) last_r1: Vec<f64>,
    pub(super) last_r2: Vec<f64>,
    pub(super) scratch: FactorizedScratch,
}

impl Factorized2dCache {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        n: usize,
        u1: &[u32],
        v1: &[u32],
        u2: &[u32],
        v2: &[u32],
        active_r1: &[f64],
        active_r2: &[f64],
        epoch: u64,
        perm_override: Option<(&[u32], &[u32])>,
        shard_spec: Option<(usize, TwoHopShardOrdering)>,
        is_f32: bool,
    ) -> Self {
        let (perm, inv_perm) = match perm_override {
            Some((p, ip)) if p.len() == n && ip.len() == n => (p.to_vec(), ip.to_vec()),
            _ => bfs_locality_perm(n, u1, v1),
        };
        let tiles_1hop = build_vtiles(n, u1, v1, &perm);
        let (tiles_2hop, cached_u2_len, tiles_2hop_shards, cached_shard_key, cached_shard_u2_len) =
            match shard_spec {
                Some((k, ordering)) => {
                    let shards = build_sharded_vtiles(n, u2, v2, &perm, k, ordering);
                    (Vec::new(), 0, shards, Some((k, ordering)), u2.len())
                }
                None => {
                    let tiles = if u2.is_empty() {
                        Vec::new()
                    } else {
                        build_vtiles(n, u2, v2, &perm)
                    };
                    (tiles, u2.len(), Vec::new(), None, 0)
                }
            };

        let scratch = if is_f32 {
            let t_attr = vec![[0.0_f32; 2]; TILE_B.min(n)];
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
            tiles_2hop,
            tiles_2hop_shards,
            cached_u2_len,
            cached_shard_key,
            cached_shard_u2_len,
            has_nonzero_r2: false,
            cached_stage_key: None,
            last_epoch: 0,
            last_r1: Vec::new(),
            last_r2: Vec::new(),
            scratch,
        };
        cache.refresh_row_scales(active_r1, active_r2, epoch);
        cache
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sync_inputs(
        &mut self,
        n: usize,
        u2: &[u32],
        v2: &[u32],
        r1: &[f64],
        r2: &[f64],
        epoch: u64,
        permuted_order: bool,
        shard_spec: Option<(usize, TwoHopShardOrdering)>,
    ) {
        self.permuted_order = permuted_order;
        match shard_spec {
            Some((k, ordering)) => {
                if self.cached_shard_key != Some((k, ordering))
                    || self.cached_shard_u2_len != u2.len()
                    || self.tiles_2hop_shards.len() != k
                {
                    self.tiles_2hop_shards =
                        build_sharded_vtiles(n, u2, v2, &self.perm, k, ordering);
                    self.cached_shard_key = Some((k, ordering));
                    self.cached_shard_u2_len = u2.len();
                    self.tiles_2hop = Vec::new();
                    self.cached_u2_len = 0;
                    self.cached_stage_key = None;
                }
            }
            None => {
                if !u2.is_empty() && (self.cached_u2_len != u2.len() || self.tiles_2hop.is_empty())
                {
                    self.tiles_2hop = build_vtiles(n, u2, v2, &self.perm);
                    self.cached_u2_len = u2.len();
                    self.cached_stage_key = None;
                } else if u2.is_empty() && !self.tiles_2hop.is_empty() {
                    self.tiles_2hop = Vec::new();
                    self.cached_u2_len = 0;
                    self.cached_stage_key = None;
                }
                if self.cached_shard_key.is_some() {
                    self.tiles_2hop_shards = Vec::new();
                    self.cached_shard_key = None;
                    self.cached_shard_u2_len = 0;
                    self.cached_stage_key = None;
                }
            }
        }
        let need_refresh = if epoch != 0 {
            self.last_epoch != epoch
        } else {
            self.last_r1.as_slice() != r1 || self.last_r2.as_slice() != r2
        };
        if need_refresh {
            self.refresh_row_scales(r1, r2, epoch);
        }
    }

    pub(super) fn refresh_row_scales(&mut self, r1: &[f64], r2: &[f64], epoch: u64) {
        self.has_nonzero_r2 = r2.iter().any(|&v| v > 0.0);
        self.cached_stage_key = None;
        self.last_epoch = epoch;
        if epoch == 0 {
            self.last_r1.clear();
            self.last_r1.extend_from_slice(r1);
            self.last_r2.clear();
            self.last_r2.extend_from_slice(r2);
        }
        match &mut self.scratch {
            FactorizedScratch::F64 { p_r1, p_r2, .. } => {
                if self.permuted_order {
                    p_r1.copy_from_slice(r1);
                    p_r2.copy_from_slice(r2);
                } else {
                    permute_row_scale_f64_into(r1, &self.inv_perm, p_r1);
                    permute_row_scale_f64_into(r2, &self.inv_perm, p_r2);
                }
            }
            FactorizedScratch::F32 {
                p_r1,
                r_norm1,
                p_r2,
                r_norm2,
                ..
            } => {
                if self.permuted_order {
                    let max_r1 = r1.iter().copied().fold(0.0_f64, f64::max);
                    if max_r1 > 0.0 {
                        let inv = 1.0 / max_r1;
                        for (dst, &v) in p_r1.iter_mut().zip(r1.iter()) {
                            *dst = (v * inv) as f32;
                        }
                        *r_norm1 = max_r1;
                    } else {
                        p_r1.fill(0.0);
                        *r_norm1 = 1.0;
                    }
                    let max_r2 = r2.iter().copied().fold(0.0_f64, f64::max);
                    if max_r2 > 0.0 {
                        let inv = 1.0 / max_r2;
                        for (dst, &v) in p_r2.iter_mut().zip(r2.iter()) {
                            *dst = (v * inv) as f32;
                        }
                        *r_norm2 = max_r2;
                    } else {
                        p_r2.fill(0.0);
                        *r_norm2 = 1.0;
                    }
                } else {
                    *r_norm1 = normalize_row_scale_into(r1, &self.inv_perm, p_r1);
                    *r_norm2 = normalize_row_scale_into(r2, &self.inv_perm, p_r2);
                }
            }
        }
    }
}
