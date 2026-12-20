//! Stratified cyclic 2-hop edge sharding policy and zero-branch `VTile` shard construction.
//!
//! Keeps 1-hop edges unsharded on every iteration while cycling through `K` disjoint 2-hop
//! half-edge shards scaled by `K` so Newton's 3rd law holds on every step and the exact
//! full-graph 2-hop force sum is recovered over every `K`-step cycle.

use egraph_core::{CoreError, CoreResult};

use super::step2d_attraction_tiled_build::{VTile, build_vtiles};

/// Deterministic half-edge ordering used to partition undirected 2-hop edges across shards.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TwoHopShardOrdering {
    /// Per-source SplitMix64-sorted cyclic assignment with a vertex-hashed starting phase.
    ///
    /// Runs in `O(|E_2| log d_2)` without global degree tables while preventing periodic stencil
    /// resonance across grid and torus topologies.
    #[default]
    PerSourceHashedCyclic,
}

/// Optimization-stage scope controlling where cyclic 2-hop edge sharding is active.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TwoHopShardStageScope {
    /// Keeps Stage 0 (`stage_idx == 0`) unsharded and shards subsequent stages (`stage_idx > 0`).
    #[default]
    AfterFirstStage,
    /// Applies sharding on all optimization stages (`stage_idx >= 0`).
    AllStages,
}

/// Evaluation policy for stratified cyclic 2-hop edge sharding (quality-vs-speed approximation).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TwoHopShardPolicy {
    /// Evaluates all active 2-hop edges on every iteration (exact legacy default).
    #[default]
    AllEdges,
    /// Evaluates shard `(step_stride * stage_iter + phase_offset) % num_shards` scaled by
    /// `num_shards as f64`, keeping all 1-hop edges active on every step.
    UnbiasedCyclic {
        /// Number of disjoint 2-hop shards (`>= 1`).
        num_shards: usize,
        /// Coprime cyclic step stride (`>= 1` and `gcd(step_stride, num_shards) == 1`).
        step_stride: usize,
        /// Initial shard index in `0..num_shards`.
        phase_offset: usize,
        /// Stage scope controlling where sharding applies.
        stage_scope: TwoHopShardStageScope,
        /// Deterministic per-source ordering used to assign half-edges to shards.
        ordering: TwoHopShardOrdering,
    },
}

#[inline]
pub(super) fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl TwoHopShardPolicy {
    /// Constructs an [`UnbiasedCyclic`](Self::UnbiasedCyclic) policy with unit stride, zero phase,
    /// [`TwoHopShardStageScope::AfterFirstStage`], and [`TwoHopShardOrdering::PerSourceHashedCyclic`].
    #[inline]
    pub fn unbiased_cyclic(num_shards: usize) -> Self {
        Self::UnbiasedCyclic {
            num_shards,
            step_stride: 1,
            phase_offset: 0,
            stage_scope: TwoHopShardStageScope::AfterFirstStage,
            ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
        }
    }

    /// Validates shard count, stride coprimality, and phase bounds with fail-fast errors.
    pub fn validate(&self) -> CoreResult<()> {
        match *self {
            Self::AllEdges => Ok(()),
            Self::UnbiasedCyclic {
                num_shards,
                step_stride,
                phase_offset,
                ..
            } => {
                if num_shards == 0 {
                    return Err(CoreError::invalid_input(
                        "TwoHopShardPolicy::UnbiasedCyclic num_shards must be >= 1",
                    ));
                }
                if step_stride == 0 {
                    return Err(CoreError::invalid_input(
                        "TwoHopShardPolicy::UnbiasedCyclic step_stride must be >= 1",
                    ));
                }
                if phase_offset >= num_shards {
                    return Err(CoreError::invalid_input(format!(
                        "TwoHopShardPolicy::UnbiasedCyclic phase_offset ({phase_offset}) must be < num_shards ({num_shards})"
                    )));
                }
                let g = gcd_usize(step_stride, num_shards);
                if g != 1 {
                    return Err(CoreError::invalid_input(format!(
                        "TwoHopShardPolicy::UnbiasedCyclic requires gcd(step_stride={step_stride}, num_shards={num_shards}) == 1, got {g}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Resolves `(num_shards, ordering, active_shard_index)` for `(stage_idx, stage_iter)`,
    /// returning `None` when all 2-hop edges should be evaluated.
    #[inline]
    pub(super) fn active_shard(
        &self,
        stage_idx: usize,
        stage_iter: usize,
    ) -> Option<(usize, TwoHopShardOrdering, usize)> {
        match *self {
            Self::AllEdges => None,
            Self::UnbiasedCyclic {
                num_shards,
                step_stride,
                phase_offset,
                stage_scope,
                ordering,
            } => {
                let active = match stage_scope {
                    TwoHopShardStageScope::AfterFirstStage => stage_idx > 0,
                    TwoHopShardStageScope::AllStages => true,
                };
                if !active {
                    return None;
                }
                debug_assert!(num_shards >= 1 && phase_offset < num_shards);
                let k = num_shards as u128;
                let s = (((step_stride % num_shards) as u128)
                    * ((stage_iter % num_shards) as u128)
                    + (phase_offset % num_shards) as u128)
                    % k;
                Some((num_shards, ordering, s as usize))
            }
        }
    }
}

/// Validates a `(num_shards, ordering, shard_idx)` descriptor passed into attraction kernels.
#[inline]
pub(super) fn validate_shard_descriptor(
    desc: (usize, TwoHopShardOrdering, usize),
) -> CoreResult<()> {
    let (num_shards, _, shard_idx) = desc;
    if num_shards == 0 {
        return Err(CoreError::invalid_input(
            "2-hop shard descriptor num_shards must be >= 1",
        ));
    }
    if shard_idx >= num_shards {
        return Err(CoreError::invalid_input(format!(
            "2-hop shard descriptor shard_idx ({shard_idx}) must be < num_shards ({num_shards})"
        )));
    }
    Ok(())
}

/// Partitions undirected 2-hop half-edges `(u2, v2)` into `num_shards` disjoint `VTile` vectors
/// using the specified deterministic ordering without allocating a per-edge shard-id array.
pub(super) fn build_sharded_vtiles(
    n: usize,
    u2: &[u32],
    v2: &[u32],
    perm: &[u32],
    num_shards: usize,
    ordering: TwoHopShardOrdering,
) -> Vec<Vec<VTile>> {
    debug_assert!(num_shards >= 1);
    debug_assert_eq!(u2.len(), v2.len());
    let m = u2.len();
    if m == 0 {
        return vec![Vec::new(); num_shards];
    }

    match ordering {
        TwoHopShardOrdering::PerSourceHashedCyclic => {
            let est = m.div_ceil(num_shards);
            let mut us: Vec<Vec<u32>> = (0..num_shards).map(|_| Vec::with_capacity(est)).collect();
            let mut vs: Vec<Vec<u32>> = (0..num_shards).map(|_| Vec::with_capacity(est)).collect();
            let mut buf: Vec<(u64, u32)> = Vec::new();

            let mut idx = 0usize;
            while idx < m {
                let u = u2[idx];
                let mut end = idx + 1;
                while end < m && u2[end] == u {
                    end += 1;
                }
                buf.clear();
                buf.reserve(end - idx);
                let u_hi = (u as u64) << 32;
                for &v in &v2[idx..end] {
                    let h = splitmix64(u_hi ^ (v as u64));
                    buf.push((h, v));
                }
                buf.sort_unstable();
                let phase = (splitmix64(u as u64) as usize) % num_shards;
                for (pos, &(_, v)) in buf.iter().enumerate() {
                    let s = (phase + pos) % num_shards;
                    us[s].push(u);
                    vs[s].push(v);
                }
                idx = end;
            }

            let mut out = Vec::with_capacity(num_shards);
            for s in 0..num_shards {
                out.push(build_vtiles(n, &us[s], &vs[s], perm));
            }
            out
        }
    }
}
