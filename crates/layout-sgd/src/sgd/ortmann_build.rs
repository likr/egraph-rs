use egraph_core::{CoreError, CoreResult, Scalar};

pub(super) use super::ortmann_build_f64::build_ortmann_from_pivots_f64;
pub(super) use super::ortmann_build_hop::build_ortmann_from_pivots_hop;
use super::pair_buffer::{SgdPairKind, SgdPairRecord};
use super::pairs::{DirectedPairAccumulator, PairStorage};

pub(super) const TILE_V: usize = 256;
pub(super) const MAX_LUT_DIST: usize = 4096;

/// Sink collecting two-sided and one-sided Ortmann pairs into either [`OrtmannSparseProblem`]
/// vectors or directly into a single-pass [`PairStorage`].
pub(super) trait OrtmannPairSink<S: Scalar> {
    fn with_capacity(two_sided_cap: usize, one_sided_cap: usize) -> Self;
    fn reserve_one_sided(&mut self, cap: usize);
    fn push_two_sided(&mut self, u: u32, v: u32, d_s: S, w_uv_s: S, w_vu_s: S) -> CoreResult<()>;
    fn push_one_sided(&mut self, p: u32, i: u32, d_s: S, w_s: S) -> CoreResult<()>;
}

pub(super) struct ProblemPairSink<S: Scalar> {
    pub(super) one_sided: Vec<SgdPairRecord<S>>,
    pub(super) two_sided: Vec<SgdPairRecord<S>>,
}

impl<S: Scalar> OrtmannPairSink<S> for ProblemPairSink<S> {
    #[inline]
    fn with_capacity(two_sided_cap: usize, _one_sided_cap: usize) -> Self {
        Self {
            one_sided: Vec::new(),
            two_sided: Vec::with_capacity(two_sided_cap),
        }
    }

    #[inline]
    fn reserve_one_sided(&mut self, cap: usize) {
        self.one_sided.reserve(cap);
    }

    #[inline]
    fn push_two_sided(&mut self, u: u32, v: u32, d_s: S, w_uv_s: S, w_vu_s: S) -> CoreResult<()> {
        self.two_sided.push(SgdPairRecord::new(
            u,
            v,
            SgdPairKind::Spring,
            d_s,
            d_s,
            w_uv_s,
            w_vu_s,
        ));
        Ok(())
    }

    #[inline]
    fn push_one_sided(&mut self, p: u32, i: u32, d_s: S, w_s: S) -> CoreResult<()> {
        self.one_sided.push(SgdPairRecord::new(
            p,
            i,
            SgdPairKind::Spring,
            d_s,
            d_s,
            S::ZERO,
            w_s,
        ));
        Ok(())
    }
}

pub(super) struct StoragePairSink<S: Scalar> {
    acc: DirectedPairAccumulator<S>,
}

impl<S: Scalar> StoragePairSink<S> {
    #[inline]
    pub(super) fn into_storage(self) -> PairStorage<S> {
        self.acc.into_storage()
    }
}

impl<S: Scalar> OrtmannPairSink<S> for StoragePairSink<S> {
    #[inline]
    fn with_capacity(two_sided_cap: usize, one_sided_cap: usize) -> Self {
        Self {
            acc: DirectedPairAccumulator::with_capacity(
                two_sided_cap.saturating_add(one_sided_cap),
            ),
        }
    }

    #[inline]
    fn reserve_one_sided(&mut self, _cap: usize) {}

    #[inline]
    fn push_two_sided(&mut self, u: u32, v: u32, d_s: S, w_uv_s: S, w_vu_s: S) -> CoreResult<()> {
        self.acc.push_s(u, v, d_s, d_s, w_uv_s, w_vu_s)
    }

    #[inline]
    fn push_one_sided(&mut self, p: u32, i: u32, d_s: S, w_s: S) -> CoreResult<()> {
        self.acc.push_s(p, i, d_s, d_s, S::ZERO, w_s)
    }
}

/// Sealed internal trait for unsigned integer hop-distance slices (`u32`, `u16`, `u8`)
/// where `Self::MAX` marks disconnected pairs.
pub(super) trait HopDistance: Copy {
    fn to_u32_or_max(self) -> u32;
}

impl HopDistance for u32 {
    #[inline]
    fn to_u32_or_max(self) -> u32 {
        self
    }
}

impl HopDistance for u16 {
    #[inline]
    fn to_u32_or_max(self) -> u32 {
        if self == u16::MAX {
            u32::MAX
        } else {
            u32::from(self)
        }
    }
}

impl HopDistance for u8 {
    #[inline]
    fn to_u32_or_max(self) -> u32 {
        if self == u8::MAX {
            u32::MAX
        } else {
            u32::from(self)
        }
    }
}

pub(super) struct PivotEdgePrep<K> {
    pub(super) pivot_slot: Vec<u32>,
    pub(super) pivot_adj: Vec<Vec<u32>>,
    pub(super) sink: K,
    pub(super) w_min_raw: f64,
    pub(super) w_max_raw: f64,
}

#[inline]
pub(super) fn record_positive_weight<S: Scalar>(w: S, w_min: &mut f64, w_max: &mut f64) {
    let wf = w.to_f64();
    if wf.is_finite() && wf > 0.0 {
        *w_min = (*w_min).min(wf);
        *w_max = (*w_max).max(wf);
    }
}

/// Builds 1-hop two-sided edge pairs, `pivot_slot`, and `pivot_adj` (only neighbors incident to
/// pivots) in a single $O(M)$ pass without sorting `edges_1hop` or running binary searches.
pub(super) fn build_edges_and_pivot_adj<S: Scalar, K: OrtmannPairSink<S>>(
    n: usize,
    positive_edges: &[(u32, u32, f64)],
    pivots: &[u32],
) -> CoreResult<PivotEdgePrep<K>> {
    let h = pivots.len();
    let mut pivot_slot = vec![u32::MAX; n];
    for (k, &p) in pivots.iter().enumerate() {
        debug_assert_eq!(pivot_slot[p as usize], u32::MAX);
        pivot_slot[p as usize] = k as u32;
    }

    let mut pivot_adj: Vec<Vec<u32>> = vec![Vec::new(); h];
    let two_sided_cap = positive_edges.len() + h.saturating_mul(h.saturating_sub(1)) / 2;
    let one_sided_cap = h.saturating_mul(n.saturating_sub(h));
    let mut sink = K::with_capacity(two_sided_cap, one_sided_cap);
    let mut w_min_raw = f64::INFINITY;
    let mut w_max_raw = 0.0_f64;

    for &(u, v, d_uv) in positive_edges {
        let d_s = S::from_f64(d_uv);
        let w_s = S::from_f64(1.0 / (d_uv * d_uv));
        if !d_s.is_finite() || d_s <= S::ZERO || !w_s.is_finite() || w_s <= S::ZERO {
            return Err(CoreError::invalid_input(format!(
                "edge ({u}, {v}) distance {d_uv} produces non-finite or non-positive spring weight"
            )));
        }
        let su = pivot_slot[u as usize];
        if su != u32::MAX {
            pivot_adj[su as usize].push(v);
        }
        let sv = pivot_slot[v as usize];
        if sv != u32::MAX {
            pivot_adj[sv as usize].push(u);
        }
        sink.push_two_sided(u, v, d_s, w_s, w_s)?;
        record_positive_weight(w_s, &mut w_min_raw, &mut w_max_raw);
    }

    Ok(PivotEdgePrep {
        pivot_slot,
        pivot_adj,
        sink,
        w_min_raw,
        w_max_raw,
    })
}

pub(super) fn build_integer_prefix_lut(sorted_dists: &[u32]) -> Vec<u32> {
    let max_lut = sorted_dists
        .last()
        .map_or(0, |&mx| (mx.saturating_mul(2) as usize).min(MAX_LUT_DIST));
    let mut lut = vec![0u32; max_lut + 1];
    let mut ptr = 0usize;
    for (d, slot) in lut.iter_mut().enumerate() {
        let d_u32 = d as u32;
        while ptr < sorted_dists.len() && sorted_dists[ptr].saturating_mul(2) <= d_u32 {
            ptr += 1;
        }
        *slot = ptr as u32;
    }
    lut
}

#[inline]
pub(super) fn lookup_integer_count(lut: &[u32], sorted_dists: &[u32], d: u32) -> usize {
    let du = d as usize;
    if du < lut.len() {
        lut[du] as usize
    } else if du <= MAX_LUT_DIST {
        sorted_dists.len()
    } else {
        sorted_dists.partition_point(|&dpj| u64::from(dpj) * 2 <= u64::from(d))
    }
}
