//! Deterministic zero-RNG block-stratified bridge scanning (`BlockStratifiedScan`) and
//! cache-line exact-gate helpers for capped 2-hop extraction.

use super::capped_2hop_policies::ExactFirstProbePolicy;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn coprime_stride(len: usize, seed: u64) -> usize {
    if len <= 2 {
        return 1;
    }
    let mut step = ((splitmix64(seed) as usize) % (len - 1)).max(1);
    while gcd_usize(step, len) != 1 {
        step += 1;
        if step >= len {
            step = 1;
        }
    }
    step
}

#[inline]
pub(super) fn gate_allows_exact(
    probe_policy: ExactFirstProbePolicy,
    pot: usize,
    non_leaf_len: usize,
    cl_cost: usize,
    max_2hop_per_node: usize,
) -> bool {
    match probe_policy {
        ExactFirstProbePolicy::Unbounded => true,
        ExactFirstProbePolicy::PotentialOnly => pot <= max_2hop_per_node,
        ExactFirstProbePolicy::PotentialGated { kappa } => {
            pot.saturating_add(non_leaf_len) <= kappa.saturating_mul(max_2hop_per_node)
        }
        ExactFirstProbePolicy::CacheLineGated { kappa_cl, .. } => {
            cl_cost <= kappa_cl.saturating_mul(max_2hop_per_node)
        }
    }
}

/// Deterministic zero-RNG block-stratified bridge scan with strict probe cap
/// `probe_kappa * max_2hop_per_node`.
///
/// Traverses non-leaf bridges in coprime-stride order, reads contiguous per-bridge slices starting
/// at a deterministic hashed offset, and water-fills residual quota across rounds while keeping
/// uniform binary output semantics.
#[allow(clippy::too_many_arguments)]
pub(super) fn sample_block_stratified_unweighted(
    u_u32: u32,
    non_leaf: &[(u32, u32)],
    adj_indices: &[u32],
    marks: &mut [u8],
    epoch: u8,
    max_2hop_per_node: usize,
    probe_kappa: usize,
    truncated_bits: &[u64],
    cursors: &mut Vec<u32>,
    fwd_v: &mut Vec<u32>,
    back_2hop: &mut Vec<(u32, u32)>,
    back_deg: &mut [u32],
) {
    let nl_len = non_leaf.len();
    let max_probes = probe_kappa.saturating_mul(max_2hop_per_node);
    if nl_len == 0 || max_2hop_per_node == 0 || max_probes == 0 {
        return;
    }

    cursors.clear();
    cursors.resize(nl_len, 0);

    let u_u64 = u_u32 as u64;
    let phase = (splitmix64(u_u64) as usize) % nl_len;
    let stride = coprime_stride(nl_len, u_u64 ^ 0x9e37_79b9_7f4a_7c15);
    let step_wrap = nl_len - stride;
    let base_quota = (max_2hop_per_node / nl_len).max(1);

    let mut used_probes = 0usize;
    let mut collected = 0usize;
    let mut round = 0usize;
    while collected < max_2hop_per_node && used_probes < max_probes {
        let mut progressed = false;
        let quota = if round == 0 { base_quota } else { 4 };
        let mut bi = phase;
        for _ in 0..nl_len {
            if collected >= max_2hop_per_node || used_probes >= max_probes {
                break;
            }
            let (ws, deg_w) = non_leaf[bi];
            let dw = deg_w as usize;
            let cursor = cursors[bi] as usize;
            if cursor < dw {
                let remaining_bridge = dw - cursor;
                let mut take = quota.min(remaining_bridge).min(max_probes - used_probes);
                if take > 0 {
                    let base_off = splitmix64((u_u64 << 32) ^ (ws as u64)) as usize;
                    let start = base_off % dw;
                    let mut pos = if start >= dw - cursor {
                        start - (dw - cursor)
                    } else {
                        start + cursor
                    };
                    let n1_w = &adj_indices[ws as usize..ws as usize + dw];
                    let mut advanced = 0usize;
                    while take > 0 && collected < max_2hop_per_node && used_probes < max_probes {
                        let v = n1_w[pos];
                        pos += 1;
                        if pos == dw {
                            pos = 0;
                        }
                        advanced += 1;
                        take -= 1;
                        used_probes += 1;
                        progressed = true;
                        let vi = v as usize;
                        if marks[vi] != epoch {
                            marks[vi] = epoch;
                            if u_u32 < v {
                                fwd_v.push(v);
                            } else if ((truncated_bits[vi >> 6] >> (vi & 63)) & 1) != 0 {
                                back_2hop.push((v, u_u32));
                                back_deg[vi] += 1;
                            }
                            collected += 1;
                        }
                    }
                    cursors[bi] = (cursor + advanced) as u32;
                }
            }
            bi = if bi >= step_wrap {
                bi - step_wrap
            } else {
                bi + stride
            };
        }
        if !progressed {
            break;
        }
        round += 1;
    }
}
