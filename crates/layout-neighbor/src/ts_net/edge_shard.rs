//! Stratified cyclic 2-hop edge sharding policy and zero-branch `VTile` shard construction.
//!
//! Keeps 1-hop edges unsharded on every iteration while cycling through `K` disjoint 2-hop
//! half-edge shards scaled by `K` so Newton's 3rd law holds on every step and the exact
//! full-graph 2-hop force sum is recovered over every `K`-step cycle.

use egraph_core::{CoreError, CoreResult};

use super::step2d_attraction_tiled_build::{VTile, build_vtiles};
use super::step2d_attraction_tiled_cache::compact_vtiles;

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
    /// Structural twin-invariant cyclic assignment over undirected 2-hop neighborhoods.
    ///
    /// Classifies vertices by exact 2-hop open/closed neighborhood fingerprints so false twins
    /// ($N_2(a) = N_2(b)$) and true twins ($N_2[a] = N_2[b]$) receive identical external shard
    /// assignments on every iteration while internal edges of true-twin cliques rotate cleanly
    /// across shards by cyclic class distance.
    TwinInvariantHashedCyclic,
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

#[inline]
pub const fn optimal_antiresonant_stride(num_shards: usize) -> usize {
    if num_shards <= 4 {
        return 1;
    }
    let mut q = num_shards / 2;
    while q > 1 {
        let mut a = q;
        let mut b = num_shards;
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        if a == 1 {
            return q;
        }
        q -= 1;
    }
    1
}

impl TwoHopShardPolicy {
    /// Constructs an [`UnbiasedCyclic`](Self::UnbiasedCyclic) policy with the anti-resonant
    /// coprime stride `q* = max_{gcd(q, K)=1, q<=K/2} q`, zero phase,
    /// [`TwoHopShardStageScope::AfterFirstStage`], and [`TwoHopShardOrdering::PerSourceHashedCyclic`].
    #[inline]
    pub fn unbiased_cyclic(num_shards: usize) -> Self {
        Self::UnbiasedCyclic {
            num_shards,
            step_stride: optimal_antiresonant_stride(num_shards),
            phase_offset: 0,
            stage_scope: TwoHopShardStageScope::AfterFirstStage,
            ordering: TwoHopShardOrdering::PerSourceHashedCyclic,
        }
    }

    /// Constructs an [`UnbiasedCyclic`](Self::UnbiasedCyclic) policy with anti-resonant stride,
    /// zero phase, [`TwoHopShardStageScope::AfterFirstStage`], and
    /// [`TwoHopShardOrdering::TwinInvariantHashedCyclic`].
    #[inline]
    pub fn twin_invariant_cyclic(num_shards: usize) -> Self {
        Self::UnbiasedCyclic {
            num_shards,
            step_stride: optimal_antiresonant_stride(num_shards),
            phase_offset: 0,
            stage_scope: TwoHopShardStageScope::AfterFirstStage,
            ordering: TwoHopShardOrdering::TwinInvariantHashedCyclic,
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
                let u_s = std::mem::take(&mut us[s]);
                let v_s = std::mem::take(&mut vs[s]);
                let mut vt = build_vtiles(n, &u_s, &v_s, perm);
                drop(u_s);
                drop(v_s);
                compact_vtiles(&mut vt);
                out.push(vt);
            }
            out
        }
        TwoHopShardOrdering::TwinInvariantHashedCyclic => {
            build_twin_invariant_sharded_vtiles(n, u2, v2, perm, num_shards)
        }
    }
}

#[inline(always)]
fn twin_open_h1(v: u32) -> u64 {
    splitmix64((v as u64) ^ 0x517c_c1b7_2722_0a95)
}

#[inline(always)]
fn twin_open_h2(v: u32) -> u64 {
    splitmix64((v as u64) ^ 0x9e37_79b9_7f4a_7c15)
}

#[inline(always)]
fn hash_twin_key(deg: u32, xor_v: u64, sum_v: u64, tag: u64) -> u64 {
    let mixed =
        splitmix64(deg as u64) ^ xor_v.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ splitmix64(sum_v);
    (splitmix64(mixed) & !0b11) | (tag & 0b11)
}

#[inline(always)]
fn twin_shard_for_edge(
    u: u32,
    v: u32,
    num_shards: usize,
    twin_sig: &[u64],
    true_twin_rank: &[u32],
    true_twin_size: &[u32],
) -> usize {
    let su = twin_sig[u as usize];
    let sv = twin_sig[v as usize];
    if su == sv {
        let m_c = true_twin_size[u as usize];
        if m_c > 1 {
            let ru = true_twin_rank[u as usize];
            let rv = true_twin_rank[v as usize];
            let diff = ru.abs_diff(rv);
            let cyc_dist = diff.min(m_c - diff);
            let base_phase = (splitmix64(su) as usize) % num_shards;
            return (base_phase + (cyc_dist.saturating_sub(1) as usize)) % num_shards;
        }
    }
    let (lo, hi) = if su <= sv { (su, sv) } else { (sv, su) };
    let h = splitmix64(lo ^ splitmix64(hi).rotate_left(17));
    (h as usize) % num_shards
}

fn build_twin_invariant_sharded_vtiles(
    n: usize,
    u2: &[u32],
    v2: &[u32],
    perm: &[u32],
    num_shards: usize,
) -> Vec<Vec<VTile>> {
    if num_shards == 1 {
        let mut vt = build_vtiles(n, u2, v2, perm);
        compact_vtiles(&mut vt);
        return vec![vt];
    }

    let m = u2.len();
    let mut deg = vec![0u32; n];
    let mut xor_open = vec![0u64; n];
    let mut sum_open = vec![0u64; n];
    for (&u, &v) in u2.iter().zip(v2.iter()) {
        if u == v {
            continue;
        }
        let ui = u as usize;
        let vi = v as usize;
        deg[ui] += 1;
        deg[vi] += 1;
        xor_open[ui] ^= twin_open_h1(v);
        xor_open[vi] ^= twin_open_h1(u);
        sum_open[ui] = sum_open[ui].wrapping_add(twin_open_h2(v));
        sum_open[vi] = sum_open[vi].wrapping_add(twin_open_h2(u));
    }

    let mut open_keys = Vec::new();
    for u in 0..n {
        if deg[u] > 0 {
            open_keys.push((deg[u], xor_open[u], sum_open[u], u as u32));
        }
    }
    open_keys.sort_unstable();

    let mut twin_sig = vec![0u64; n];
    let mut is_false_twin = vec![false; n];
    let mut i = 0usize;
    while i < open_keys.len() {
        let (d, x, s, _) = open_keys[i];
        let mut j = i + 1;
        while j < open_keys.len()
            && open_keys[j].0 == d
            && open_keys[j].1 == x
            && open_keys[j].2 == s
        {
            j += 1;
        }
        if j - i >= 2 {
            let sig = hash_twin_key(d, x, s, 0b01);
            for &(_, _, _, u) in &open_keys[i..j] {
                let ui = u as usize;
                twin_sig[ui] = sig;
                is_false_twin[ui] = true;
            }
        }
        i = j;
    }
    drop(open_keys);

    let mut closed_keys = Vec::new();
    for u in 0..n {
        if deg[u] > 0 && !is_false_twin[u] {
            let u32_id = u as u32;
            closed_keys.push((
                deg[u] + 1,
                xor_open[u] ^ twin_open_h1(u32_id),
                sum_open[u].wrapping_add(twin_open_h2(u32_id)),
                u32_id,
            ));
        }
    }
    drop(deg);
    drop(xor_open);
    drop(sum_open);
    drop(is_false_twin);
    closed_keys.sort_unstable();

    let mut true_twin_rank = vec![0u32; n];
    let mut true_twin_size = vec![1u32; n];
    let mut ci = 0usize;
    while ci < closed_keys.len() {
        let (d, x, s, _) = closed_keys[ci];
        let mut cj = ci + 1;
        while cj < closed_keys.len()
            && closed_keys[cj].0 == d
            && closed_keys[cj].1 == x
            && closed_keys[cj].2 == s
        {
            cj += 1;
        }
        let run_len = cj - ci;
        if run_len >= 2 {
            let sig = hash_twin_key(d, x, s, 0b10);
            let m_c = run_len as u32;
            for (rank, &(_, _, _, u)) in closed_keys[ci..cj].iter().enumerate() {
                let ui = u as usize;
                twin_sig[ui] = sig;
                true_twin_rank[ui] = rank as u32;
                true_twin_size[ui] = m_c;
            }
        } else {
            let u = closed_keys[ci].3;
            let ui = u as usize;
            twin_sig[ui] = (splitmix64((u as u64) ^ 0xa076_1d64_78bd_642f) & !0b11) | 0b11;
            true_twin_size[ui] = 1;
        }
        ci = cj;
    }
    drop(closed_keys);

    let mut counts = vec![0usize; num_shards];
    for idx in 0..m {
        let s = twin_shard_for_edge(
            u2[idx],
            v2[idx],
            num_shards,
            &twin_sig,
            &true_twin_rank,
            &true_twin_size,
        );
        counts[s] += 1;
    }
    let mut us: Vec<Vec<u32>> = counts.iter().map(|&c| Vec::with_capacity(c)).collect();
    let mut vs: Vec<Vec<u32>> = counts.iter().map(|&c| Vec::with_capacity(c)).collect();
    for idx in 0..m {
        let u = u2[idx];
        let v = v2[idx];
        let s = twin_shard_for_edge(
            u,
            v,
            num_shards,
            &twin_sig,
            &true_twin_rank,
            &true_twin_size,
        );
        us[s].push(u);
        vs[s].push(v);
    }
    drop(twin_sig);
    drop(true_twin_rank);
    drop(true_twin_size);

    let mut out = Vec::with_capacity(num_shards);
    for s in 0..num_shards {
        let u_s = std::mem::take(&mut us[s]);
        let v_s = std::mem::take(&mut vs[s]);
        let mut vt = build_vtiles(n, &u_s, &v_s, perm);
        drop(u_s);
        drop(v_s);
        compact_vtiles(&mut vt);
        out.push(vt);
    }
    out
}

#[cfg(test)]
#[path = "edge_shard_tests.rs"]
mod tests;
