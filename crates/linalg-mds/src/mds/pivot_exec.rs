use egraph_core::{CoreError, CoreResult, EdgeWeight, EuclideanLayout, Graph};
use egraph_linalg::{
    BfsWorkspace, CompactPivotDistances, DijkstraWorkspace, select_maxmin_sp_pivots,
    select_maxmin_sp_pivots_with_compact_distances,
};

const U8_TO_F64: [f64; 256] = {
    let mut lut = [0.0_f64; 256];
    let mut i = 0usize;
    while i < 255 {
        lut[i] = i as f64;
        i += 1;
    }
    lut[255] = f64::INFINITY;
    lut
};

use super::normalize::normalize_euclidean_layout;
use super::pivot::{PivotMds, PivotMdsSource};
use super::pivot_kernel::{PivotMdsReport, mds_from_row_major_distances};
use super::pivot_kernel_major::mds_from_pivot_major_distances;
use super::storage::{set_storage_row, validate_distance_slice, zero_euclidean_layout};

fn validate_pivot_major_dims(
    has_explicit_pivots: bool,
    slice_len: usize,
    num_nodes: usize,
    num_pivots: usize,
    ctx: &'static str,
) -> CoreResult<()> {
    if has_explicit_pivots {
        return Err(CoreError::invalid_input(format!(
            "PivotMds::with_pivots cannot be combined with {ctx}"
        )));
    }
    if num_pivots == 0 {
        return Err(CoreError::invalid_input("num_pivots must be >= 1"));
    }
    let expected = num_pivots
        .checked_mul(num_nodes)
        .ok_or_else(|| CoreError::invalid_input("pivot_mds distance matrix size overflow"))?;
    if slice_len != expected {
        return Err(CoreError::dimension_mismatch(expected, slice_len, ctx));
    }
    Ok(())
}

fn validate_distance_pivot_rows(
    pivot_rows: Option<&[usize]>,
    num_nodes: usize,
    num_pivots: usize,
    needs_b_pp: bool,
) -> CoreResult<()> {
    match pivot_rows {
        Some(rows) => {
            if rows.len() != num_pivots {
                return Err(CoreError::dimension_mismatch(
                    num_pivots,
                    rows.len(),
                    "PivotMds::pivot_rows",
                ));
            }
            for &r in rows {
                if r >= num_nodes {
                    return Err(CoreError::index_out_of_bounds(
                        r,
                        num_nodes,
                        "PivotMds::pivot_rows",
                    ));
                }
            }
            Ok(())
        }
        None if needs_b_pp => Err(CoreError::invalid_input(
            "PivotMds spectral/evr2 policy requires pivot row indices; pass PivotMds::with_pivot_rows(...) for distance-matrix sources",
        )),
        None => Ok(()),
    }
}

impl<L: EuclideanLayout, W: EdgeWeight> PivotMds<'_, L, W> {
    /// Writes the projected coordinates into an existing preallocated `layout` and returns the
    /// accompanying [`PivotMdsReport`].
    pub fn generate_into_with_report(&self, layout: &mut L) -> CoreResult<PivotMdsReport> {
        let expected_nodes = self.num_nodes();
        if layout.len() != expected_nodes {
            return Err(CoreError::dimension_mismatch(
                expected_nodes,
                layout.len(),
                "PivotMds::generate_into_with_report::num_nodes",
            ));
        }
        let dims = layout.dims();
        if dims == 0 {
            return Err(CoreError::invalid_input("layout dims must be >= 1"));
        }
        if let Some(cfg_dims) = self.config.dims
            && cfg_dims != dims
        {
            return Err(CoreError::dimension_mismatch(
                cfg_dims,
                dims,
                "PivotMds::generate_into_with_report::dims",
            ));
        }
        self.generate_into_layout_with_report(layout, dims)
    }

    pub(super) fn generate_into_layout(&self, layout: &mut L, dims: usize) -> CoreResult<()> {
        let _ = self.generate_into_layout_with_report(layout, dims)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pivot_major_source<D, C>(
        &self,
        layout: &mut L,
        dims: usize,
        distances_kn: &[D],
        num_nodes: usize,
        num_pivots: usize,
        to_f64: C,
    ) -> CoreResult<PivotMdsReport>
    where
        D: Copy,
        C: Fn(D) -> f64,
    {
        let needs_b_pp =
            self.config.spectral_policy.requires_b_pp() || self.config.evr2_policy.requires_b_pp();
        validate_distance_pivot_rows(self.pivot_rows, num_nodes, num_pivots, needs_b_pp)?;
        if num_nodes > 1 {
            let mut storage = layout.as_euclidean_storage_mut();
            mds_from_pivot_major_distances(
                num_nodes,
                num_pivots,
                dims,
                self.config.tile_nodes,
                self.pivot_rows,
                self.config.spectral_policy,
                self.config.evr2_policy,
                distances_kn,
                to_f64,
                |i, vals| set_storage_row(&mut storage, i, vals),
            )
        } else {
            zero_euclidean_layout(layout);
            Ok(PivotMdsReport::trivial())
        }
    }

    pub(super) fn generate_into_layout_with_report(
        &self,
        layout: &mut L,
        dims: usize,
    ) -> CoreResult<PivotMdsReport> {
        self.config.validate()?;
        self.validate_target_std()?;
        let needs_b_pp =
            self.config.spectral_policy.requires_b_pp() || self.config.evr2_policy.requires_b_pp();
        let report = match self.source {
            PivotMdsSource::Distances {
                distances_nk,
                num_nodes,
                num_pivots,
            } => {
                if self.pivots.is_some() {
                    return Err(CoreError::invalid_input(
                        "PivotMds::with_pivots cannot be combined with from_distances",
                    ));
                }
                if num_pivots == 0 {
                    return Err(CoreError::invalid_input("num_pivots must be >= 1"));
                }
                let expected = num_nodes.checked_mul(num_pivots).ok_or_else(|| {
                    CoreError::invalid_input("pivot_mds distance matrix size overflow")
                })?;
                if distances_nk.len() != expected {
                    return Err(CoreError::dimension_mismatch(
                        expected,
                        distances_nk.len(),
                        "PivotMds::from_distances::distances_nk",
                    ));
                }
                validate_distance_slice(distances_nk, "PivotMds::from_distances::distances_nk")?;
                validate_distance_pivot_rows(self.pivot_rows, num_nodes, num_pivots, needs_b_pp)?;
                if num_nodes > 1 {
                    let mut storage = layout.as_euclidean_storage_mut();
                    mds_from_row_major_distances(
                        num_nodes,
                        num_pivots,
                        dims,
                        self.pivot_rows,
                        self.config.spectral_policy,
                        self.config.evr2_policy,
                        |i, row_buf| {
                            row_buf.copy_from_slice(
                                &distances_nk[i * num_pivots..(i + 1) * num_pivots],
                            );
                        },
                        |i, vals| set_storage_row(&mut storage, i, vals),
                    )?
                } else {
                    zero_euclidean_layout(layout);
                    PivotMdsReport::trivial()
                }
            }
            PivotMdsSource::PivotDistances {
                distances_kn,
                num_nodes,
                num_pivots,
            } => {
                let ctx = "PivotMds::from_pivot_distances::pivot_distances_kn";
                validate_pivot_major_dims(
                    self.pivots.is_some(),
                    distances_kn.len(),
                    num_nodes,
                    num_pivots,
                    ctx,
                )?;
                validate_distance_slice(distances_kn, ctx)?;
                self.run_pivot_major_source(
                    layout,
                    dims,
                    distances_kn,
                    num_nodes,
                    num_pivots,
                    |d| d,
                )?
            }
            PivotMdsSource::PivotDistancesU32 {
                distances_kn,
                num_nodes,
                num_pivots,
            } => {
                let ctx = "PivotMds::from_pivot_distances_u32::pivot_distances_kn";
                validate_pivot_major_dims(
                    self.pivots.is_some(),
                    distances_kn.len(),
                    num_nodes,
                    num_pivots,
                    ctx,
                )?;
                self.run_pivot_major_source(
                    layout,
                    dims,
                    distances_kn,
                    num_nodes,
                    num_pivots,
                    |d| {
                        if d == u32::MAX {
                            f64::INFINITY
                        } else {
                            f64::from(d)
                        }
                    },
                )?
            }
            PivotMdsSource::PivotDistancesU16 {
                distances_kn,
                num_nodes,
                num_pivots,
            } => {
                let ctx = "PivotMds::from_pivot_distances_u16::pivot_distances_kn";
                validate_pivot_major_dims(
                    self.pivots.is_some(),
                    distances_kn.len(),
                    num_nodes,
                    num_pivots,
                    ctx,
                )?;
                self.run_pivot_major_source(
                    layout,
                    dims,
                    distances_kn,
                    num_nodes,
                    num_pivots,
                    |d| {
                        if d == u16::MAX {
                            f64::INFINITY
                        } else {
                            f64::from(d)
                        }
                    },
                )?
            }
            PivotMdsSource::PivotDistancesU8 {
                distances_kn,
                num_nodes,
                num_pivots,
            } => {
                let ctx = "PivotMds::from_pivot_distances_u8::pivot_distances_kn";
                validate_pivot_major_dims(
                    self.pivots.is_some(),
                    distances_kn.len(),
                    num_nodes,
                    num_pivots,
                    ctx,
                )?;
                self.run_pivot_major_source(
                    layout,
                    dims,
                    distances_kn,
                    num_nodes,
                    num_pivots,
                    |d| {
                        if d == u8::MAX {
                            f64::INFINITY
                        } else {
                            f64::from(d)
                        }
                    },
                )?
            }
            PivotMdsSource::Graph(graph) => {
                if self.pivot_rows.is_some() {
                    return Err(CoreError::invalid_input(
                        "PivotMds::with_pivot_rows is only valid for distance-matrix sources; use PivotMds::with_pivots for Graph inputs",
                    ));
                }
                let n = graph.num_nodes();
                let owned_pivots;
                let mut precomputed_distances_kn: Option<CompactPivotDistances> = None;
                let pivots: &[u32] = match self.pivots {
                    Some(piv) => {
                        for &p in piv {
                            if (p as usize) >= n {
                                return Err(CoreError::index_out_of_bounds(
                                    p as usize,
                                    n,
                                    "PivotMds::pivots",
                                ));
                            }
                        }
                        if n > 0 && piv.is_empty() {
                            return Err(CoreError::invalid_input("pivots must not be empty"));
                        }
                        piv
                    }
                    None => {
                        if self.config.num_pivots == 0 {
                            return Err(CoreError::invalid_input("num_pivots must be >= 1"));
                        }
                        if n <= 1 {
                            &[]
                        } else if !graph.is_weighted() && self.config.num_pivots >= 2 {
                            let (piv, dists) = select_maxmin_sp_pivots_with_compact_distances(
                                graph,
                                self.config.num_pivots,
                                self.config.seed,
                                self.config.min_degree,
                            )?;
                            owned_pivots = piv;
                            precomputed_distances_kn = Some(dists);
                            &owned_pivots
                        } else {
                            owned_pivots = select_maxmin_sp_pivots(
                                graph,
                                self.config.num_pivots,
                                self.config.seed,
                                self.config.min_degree,
                            )?;
                            &owned_pivots
                        }
                    }
                };

                if n <= 1 || pivots.len() < 2 {
                    zero_euclidean_layout(layout);
                    PivotMdsReport::trivial()
                } else if let Some(distances_kn) = precomputed_distances_kn {
                    let pivot_rows_vec: Option<Vec<usize>> =
                        needs_b_pp.then(|| pivots.iter().map(|&p| p as usize).collect());
                    let mut storage = layout.as_euclidean_storage_mut();
                    match distances_kn {
                        CompactPivotDistances::U8(d8) => mds_from_pivot_major_distances(
                            n,
                            pivots.len(),
                            dims,
                            self.config.tile_nodes,
                            pivot_rows_vec.as_deref(),
                            self.config.spectral_policy,
                            self.config.evr2_policy,
                            &d8,
                            |d| U8_TO_F64[d as usize],
                            |i, vals| set_storage_row(&mut storage, i, vals),
                        )?,
                        CompactPivotDistances::U32(d32) => mds_from_pivot_major_distances(
                            n,
                            pivots.len(),
                            dims,
                            self.config.tile_nodes,
                            pivot_rows_vec.as_deref(),
                            self.config.spectral_policy,
                            self.config.evr2_policy,
                            &d32,
                            |d| {
                                if d == u32::MAX {
                                    f64::INFINITY
                                } else {
                                    f64::from(d)
                                }
                            },
                            |i, vals| set_storage_row(&mut storage, i, vals),
                        )?,
                        _ => {
                            return Err(CoreError::unsupported(
                                "unsupported CompactPivotDistances variant",
                            ));
                        }
                    }
                } else {
                    self.compute_graph_with_pivots(graph, pivots, layout, dims, needs_b_pp)?
                }
            }
        };

        if let Some(t_std) = self.config.target_std {
            normalize_euclidean_layout(layout, t_std, self.config.seed)?;
        }
        if layout.validate_finite().is_err() {
            return Err(CoreError::numerical_breakdown(
                "PivotMds projection overflowed output scalar",
            ));
        }
        Ok(report)
    }

    fn compute_graph_with_pivots(
        &self,
        graph: &Graph<W>,
        pivots: &[u32],
        layout: &mut L,
        dims: usize,
        needs_b_pp: bool,
    ) -> CoreResult<PivotMdsReport> {
        let n = graph.num_nodes();
        let k = pivots.len();
        let total = n
            .checked_mul(k)
            .ok_or_else(|| CoreError::invalid_input("pivot_mds distance matrix size overflow"))?;
        let pivot_rows_vec: Option<Vec<usize>> =
            needs_b_pp.then(|| pivots.iter().map(|&p| p as usize).collect());

        if graph.is_weighted() {
            let mut distances_kn = vec![f64::INFINITY; total];
            let mut ws = DijkstraWorkspace::new(n);
            for (col, &p) in pivots.iter().enumerate() {
                ws.dijkstra_from(graph, p as usize, &mut distances_kn[col * n..(col + 1) * n])?;
            }
            let mut storage = layout.as_euclidean_storage_mut();
            return mds_from_pivot_major_distances(
                n,
                k,
                dims,
                self.config.tile_nodes,
                pivot_rows_vec.as_deref(),
                self.config.spectral_policy,
                self.config.evr2_policy,
                &distances_kn,
                |d| d,
                |i, vals| set_storage_row(&mut storage, i, vals),
            );
        }

        let mut ws = BfsWorkspace::new(n);

        if n <= u16::MAX as usize {
            let mut dist_col = vec![u32::MAX; n];
            let mut distances_kn = vec![u16::MAX; total];
            for (col, &p) in pivots.iter().enumerate() {
                ws.bfs_from_u32(graph, p as usize, &mut dist_col)?;
                let dst = &mut distances_kn[col * n..(col + 1) * n];
                for (out, &d) in dst.iter_mut().zip(dist_col.iter()) {
                    *out = if d == u32::MAX { u16::MAX } else { d as u16 };
                }
            }
            let mut storage = layout.as_euclidean_storage_mut();
            mds_from_pivot_major_distances(
                n,
                k,
                dims,
                self.config.tile_nodes,
                pivot_rows_vec.as_deref(),
                self.config.spectral_policy,
                self.config.evr2_policy,
                &distances_kn,
                |d| {
                    if d == u16::MAX {
                        f64::INFINITY
                    } else {
                        f64::from(d)
                    }
                },
                |i, vals| set_storage_row(&mut storage, i, vals),
            )
        } else {
            let mut distances_kn = vec![u32::MAX; total];
            for (col, &p) in pivots.iter().enumerate() {
                ws.bfs_from_u32(graph, p as usize, &mut distances_kn[col * n..(col + 1) * n])?;
            }
            let mut storage = layout.as_euclidean_storage_mut();
            mds_from_pivot_major_distances(
                n,
                k,
                dims,
                self.config.tile_nodes,
                pivot_rows_vec.as_deref(),
                self.config.spectral_policy,
                self.config.evr2_policy,
                &distances_kn,
                |d| {
                    if d == u32::MAX {
                        f64::INFINITY
                    } else {
                        f64::from(d)
                    }
                },
                |i, vals| set_storage_row(&mut storage, i, vals),
            )
        }
    }
}
