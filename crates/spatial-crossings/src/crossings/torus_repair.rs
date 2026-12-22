use super::double_double::{Dd, dd_cmp};
use super::euclidean_geom::segments_geometrically_intersect;
use super::geometry::Seg;
use super::torus_clip::{ClippedTorusSeg, TORUS_MAX, clamp_unit};
use super::torus_exact::segs_intersect_exact_f64;

#[inline]
pub(super) fn both_intersect(a: [f64; 4], b: [f64; 4]) -> bool {
    segs_intersect_exact_f64(a, b)
        && segments_geometrically_intersect(
            &Seg::from_endpoints(0, 0, 1, a[0], a[1], a[2], a[3]),
            &Seg::from_endpoints(1, 2, 3, b[0], b[1], b[2], b[3]),
        )
}

#[inline]
fn step_torus_ulp(v: f64, delta: i32) -> Option<f64> {
    let bits = if v == 0.0 { 0_u64 } else { v.to_bits() };
    let target = (bits as i128) + (delta as i128);
    if target < 0 || target > TORUS_MAX.to_bits() as i128 {
        None
    } else {
        let f = f64::from_bits(target as u64);
        Some(if f == 0.0 { 0.0 } else { f })
    }
}

#[inline]
fn bracket_dd(val: Dd) -> [f64; 2] {
    let f = clamp_unit(val.to_f64());
    match dd_cmp(Dd::from_f64(f), val) {
        std::cmp::Ordering::Equal => [f, f],
        std::cmp::Ordering::Less => [f, step_torus_ulp(f, 1).unwrap_or(f)],
        std::cmp::Ordering::Greater => [step_torus_ulp(f, -1).unwrap_or(f), f],
    }
}

#[inline]
fn ulp_cost(orig: [f64; 4], cand: [f64; 4]) -> u64 {
    let mut sum = 0_u64;
    for i in 0..4 {
        let b0 = if orig[i] == 0.0 { 0 } else { orig[i].to_bits() };
        let b1 = if cand[i] == 0.0 { 0 } else { cand[i].to_bits() };
        sum += b0.abs_diff(b1);
    }
    sum
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RepairTier {
    None,
    Tier1Bracket,
    Tier2UlpNudge,
    Tier3Snap,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct RepairDiagnostic {
    pub(super) tier1_count: usize,
    pub(super) tier2_count: usize,
    pub(super) tier3_count: usize,
    pub(super) max_angular_distortion_rad: f64,
}

#[cfg(test)]
impl RepairDiagnostic {
    #[inline]
    pub(super) fn record(&mut self, tier: RepairTier, angle_dist_rad: f64) {
        match tier {
            RepairTier::None => {}
            RepairTier::Tier1Bracket => self.tier1_count += 1,
            RepairTier::Tier2UlpNudge => self.tier2_count += 1,
            RepairTier::Tier3Snap => self.tier3_count += 1,
        }
        if angle_dist_rad > self.max_angular_distortion_rad {
            self.max_angular_distortion_rad = angle_dist_rad;
        }
    }
}

#[cfg(test)]
#[inline]
fn seg_angular_distortion_rad(orig: [f64; 4], repaired: [f64; 4]) -> f64 {
    let dx0 = orig[2] - orig[0];
    let dy0 = orig[3] - orig[1];
    let dx1 = repaired[2] - repaired[0];
    let dy1 = repaired[3] - repaired[1];
    let l0 = dx0.hypot(dy0);
    let l1 = dx1.hypot(dy1);
    if l0 == 0.0 || l1 == 0.0 {
        return 0.0;
    }
    let cross = (dx0 * dy1 - dy0 * dx1).abs();
    let dot = dx0 * dx1 + dy0 * dy1;
    cross.atan2(dot)
}

#[cfg(test)]
pub(super) fn ensure_intersecting_pair_with_diag(
    ca: &ClippedTorusSeg,
    cb: &ClippedTorusSeg,
    xi_s: Dd,
    yi_s: Dd,
) -> ([f64; 4], [f64; 4], RepairTier, f64) {
    let (ra, rb, tier) = ensure_intersecting_pair_inner(ca, cb, xi_s, yi_s);
    let dist =
        seg_angular_distortion_rad(ca.coords, ra).max(seg_angular_distortion_rad(cb.coords, rb));
    (ra, rb, tier, dist)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InnerRepairTier {
    None,
    Tier1Bracket,
    Tier2UlpNudge,
    Tier3Snap,
}

#[cfg(test)]
impl From<InnerRepairTier> for RepairTier {
    fn from(t: InnerRepairTier) -> Self {
        match t {
            InnerRepairTier::None => Self::None,
            InnerRepairTier::Tier1Bracket => Self::Tier1Bracket,
            InnerRepairTier::Tier2UlpNudge => Self::Tier2UlpNudge,
            InnerRepairTier::Tier3Snap => Self::Tier3Snap,
        }
    }
}

#[cfg(test)]
fn ensure_intersecting_pair_inner(
    ca: &ClippedTorusSeg,
    cb: &ClippedTorusSeg,
    xi_s: Dd,
    yi_s: Dd,
) -> ([f64; 4], [f64; 4], RepairTier) {
    let (ra, rb, inner_tier) = ensure_intersecting_pair_core(ca, cb, xi_s, yi_s);
    (ra, rb, inner_tier.into())
}

fn ensure_intersecting_pair_core(
    ca: &ClippedTorusSeg,
    cb: &ClippedTorusSeg,
    xi_s: Dd,
    yi_s: Dd,
) -> ([f64; 4], [f64; 4], InnerRepairTier) {
    if both_intersect(ca.coords, cb.coords) {
        return (ca.coords, cb.coords, InnerRepairTier::None);
    }

    // Tier 1: 1-ULP bracket search over rounded free coordinates from DD clipping.
    let mut free_slots: [(bool, usize, [f64; 2]); 4] = [(false, 0, [0.0, 0.0]); 4];
    let mut n_free = 0usize;
    for (is_b, seg) in [(false, ca), (true, cb)] {
        for (idx, opt_dd) in seg.free_dd.iter().enumerate() {
            if let Some(val_dd) = *opt_dd
                && n_free < 4
            {
                free_slots[n_free] = (is_b, idx, bracket_dd(val_dd));
                n_free += 1;
            }
        }
    }
    if n_free > 0 {
        let mut best: Option<(u64, [f64; 4], [f64; 4])> = None;
        let combos = 1usize << n_free;
        for mask in 1..combos {
            let mut ta = ca.coords;
            let mut tb = cb.coords;
            for (bit, &(is_b, idx, br)) in free_slots[..n_free].iter().enumerate() {
                let pick = br[(mask >> bit) & 1];
                if is_b {
                    tb[idx] = pick;
                } else {
                    ta[idx] = pick;
                }
            }
            if both_intersect(ta, tb) {
                let cost = ulp_cost(ca.coords, ta) + ulp_cost(cb.coords, tb);
                if best.as_ref().is_none_or(|(bc, _, _)| cost < *bc) {
                    best = Some((cost, ta, tb));
                }
            }
        }
        if let Some((_, ta, tb)) = best {
            return (ta, tb, InnerRepairTier::Tier1Bracket);
        }
    }

    // Tier 2: 1-2 ULP single-coordinate nudge (preferring non-boundary coords first).
    let is_boundary = |v: f64| v == 0.0 || v == TORUS_MAX;
    for prefer_interior in [true, false] {
        for mag in [1_i32, -1, 2, -2] {
            for is_b in [false, true] {
                for idx in 0..4 {
                    let orig = if is_b { cb.coords[idx] } else { ca.coords[idx] };
                    if prefer_interior && is_boundary(orig) {
                        continue;
                    }
                    let Some(nudged) = step_torus_ulp(orig, mag) else {
                        continue;
                    };
                    let mut ta = ca.coords;
                    let mut tb = cb.coords;
                    if is_b {
                        tb[idx] = nudged;
                    } else {
                        ta[idx] = nudged;
                    }
                    if both_intersect(ta, tb) {
                        return (ta, tb, InnerRepairTier::Tier2UlpNudge);
                    }
                }
            }
        }
    }

    // Tier 3: unconditional exact crossing anchor fallback.
    let ix = clamp_unit(xi_s.to_f64());
    let iy = clamp_unit(yi_s.to_f64());
    let snap_closest = |mut s: [f64; 4]| {
        let d0 = (s[0] - ix).hypot(s[1] - iy);
        let d1 = (s[2] - ix).hypot(s[3] - iy);
        if d0 <= d1 {
            s[0] = ix;
            s[1] = iy;
        } else {
            s[2] = ix;
            s[3] = iy;
        }
        s
    };
    let ra = snap_closest(ca.coords);
    let rb = snap_closest(cb.coords);
    (ra, rb, InnerRepairTier::Tier3Snap)
}

/// Repairs clipped `[0.0, TORUS_MAX]^2` segments for a `non_gap` crossing so both exact and
/// `f64` segment-intersection predicates hold with minimal (typically 0-1 ULP) perturbation.
pub(super) fn ensure_intersecting_pair(
    ca: &ClippedTorusSeg,
    cb: &ClippedTorusSeg,
    xi_s: Dd,
    yi_s: Dd,
) -> ([f64; 4], [f64; 4]) {
    let (ra, rb, _) = ensure_intersecting_pair_core(ca, cb, xi_s, yi_s);
    (ra, rb)
}
