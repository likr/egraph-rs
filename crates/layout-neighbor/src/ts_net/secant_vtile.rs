//! BFS-permuted, `VTile`-blocked (`TILE_B = 8192`) cache for secant-Laplacian assembly,
//! 2-RHS SpMV, and scale-normalized polish attraction on factorized 1+2-hop affinities.

use egraph_neighborhood::RowNormalized12HopAffinities;

use super::edge_shard::{TwoHopShardOrdering, build_sharded_vtiles};
use super::scale_polish::scale_normalized_attr_factor;
use super::step2d_attraction_tiled_build::{TILE_B, VTile, bfs_locality_perm, build_vtiles};
use super::step2d_attraction_tiled_cache::compact_vtiles;

#[inline]
fn vtile_edge_count(tile: &VTile) -> usize {
    tile.single_u.len() + 2 * tile.pair_u.len() + tile.v_local.len()
}

#[inline]
fn vtiles_total_edges(tiles: &[VTile]) -> usize {
    tiles.iter().map(vtile_edge_count).sum()
}

#[inline]
pub(super) fn should_use_secant_vtile(
    aff: &RowNormalized12HopAffinities,
    active_u2_len: usize,
    twohop_shard: Option<(usize, TwoHopShardOrdering, usize)>,
) -> bool {
    aff.deg_scale().is_empty()
        && aff.weights_2hop().is_none_or(<[f32]>::is_empty)
        && (twohop_shard.is_some()
            || (aff.num_nodes() >= 128 && aff.num_undirected_1hop() + active_u2_len >= 4096))
}

#[inline(always)]
pub(super) fn eval_attr_q(r2: f64, attr_b: f64, is_b1: bool) -> f64 {
    if is_b1 {
        1.0 / (1.0 + r2)
    } else {
        scale_normalized_attr_factor(r2, attr_b)
    }
}

/// Reusable BFS-permuted `VTile` cache and scratch buffers for secant-Laplacian assembly,
/// 2-RHS SpMV, and polish attraction.
#[derive(Debug, Clone, Default)]
pub(super) struct SecantVTileCache {
    pub(super) num_nodes: usize,
    pub(super) perm: Vec<u32>,
    pub(super) inv_perm: Vec<u32>,
    pub(super) tiles_1hop: Vec<VTile>,
    pub(super) edges_1hop: usize,
    pub(super) tiles_2hop: Vec<VTile>,
    pub(super) edges_2hop: usize,
    cached_u2_len: usize,
    pub(super) tiles_2hop_shards: Vec<Vec<VTile>>,
    pub(super) edges_2hop_shards: Vec<usize>,
    cached_shard_key: Option<(usize, TwoHopShardOrdering)>,
    cached_shard_u2_len: usize,
    pub(super) p_xyr: Vec<[f64; 3]>,
    pub(super) p_attr: Vec<[f64; 2]>,
    pub(super) p_diag: Vec<f64>,
    pub(super) p_vxy: Vec<[f64; 2]>,
    pub(super) p_out: Vec<[f64; 2]>,
    pub(super) t_attr: Vec<[f64; 2]>,
    pub(super) t_diag: Vec<f64>,
    pub(super) t_out: Vec<[f64; 2]>,
}

impl SecantVTileCache {
    pub(super) fn sync(
        &mut self,
        n: usize,
        u1: &[u32],
        v1: &[u32],
        u2: &[u32],
        v2: &[u32],
        shard_spec: Option<(usize, TwoHopShardOrdering)>,
    ) {
        if self.num_nodes != n || self.perm.len() != n || self.inv_perm.len() != n {
            let (perm, inv_perm) = bfs_locality_perm(n, u1, v1);
            let mut tiles_1hop = build_vtiles(n, u1, v1, &perm);
            compact_vtiles(&mut tiles_1hop);
            self.edges_1hop = vtiles_total_edges(&tiles_1hop);
            self.tiles_1hop = tiles_1hop;
            self.perm = perm;
            self.inv_perm = inv_perm;
            self.num_nodes = n;
            self.tiles_2hop.clear();
            self.edges_2hop = 0;
            self.cached_u2_len = 0;
            self.tiles_2hop_shards.clear();
            self.edges_2hop_shards.clear();
            self.cached_shard_key = None;
            self.cached_shard_u2_len = 0;
            self.p_xyr.resize(n, [0.0; 3]);
            self.p_attr.resize(n, [0.0; 2]);
            self.p_diag.resize(n, 0.0);
            self.p_vxy.resize(n, [0.0; 2]);
            self.p_out.resize(n, [0.0; 2]);
            let t_len = if n <= TILE_B { 0 } else { TILE_B };
            self.t_attr.resize(t_len, [0.0; 2]);
            self.t_diag.resize(t_len, 0.0);
            self.t_out.resize(t_len, [0.0; 2]);
        }

        match shard_spec {
            Some((k, ordering)) => {
                if self.cached_shard_key != Some((k, ordering))
                    || self.cached_shard_u2_len != u2.len()
                    || self.tiles_2hop_shards.len() != k
                {
                    let mut shards = build_sharded_vtiles(n, u2, v2, &self.perm, k, ordering);
                    shards.shrink_to_fit();
                    self.edges_2hop_shards =
                        shards.iter().map(|vt| vtiles_total_edges(vt)).collect();
                    self.tiles_2hop_shards = shards;
                    self.cached_shard_key = Some((k, ordering));
                    self.cached_shard_u2_len = u2.len();
                    self.tiles_2hop = Vec::new();
                    self.edges_2hop = 0;
                    self.cached_u2_len = 0;
                }
            }
            None => {
                if !u2.is_empty() && (self.cached_u2_len != u2.len() || self.tiles_2hop.is_empty())
                {
                    let mut tiles = build_vtiles(n, u2, v2, &self.perm);
                    compact_vtiles(&mut tiles);
                    self.edges_2hop = vtiles_total_edges(&tiles);
                    self.tiles_2hop = tiles;
                    self.cached_u2_len = u2.len();
                } else if u2.is_empty() && !self.tiles_2hop.is_empty() {
                    self.tiles_2hop = Vec::new();
                    self.edges_2hop = 0;
                    self.cached_u2_len = 0;
                }
                if self.cached_shard_key.is_some() {
                    self.tiles_2hop_shards = Vec::new();
                    self.edges_2hop_shards = Vec::new();
                    self.cached_shard_key = None;
                    self.cached_shard_u2_len = 0;
                }
            }
        }
    }
}
