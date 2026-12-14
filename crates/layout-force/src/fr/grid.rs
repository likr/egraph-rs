use egraph_core::{CoreError, CoreResult, DeterministicRng, ForceBufferMut};

use super::helpers::{Grid3Cell, Grid3Entry, GridCell, GridEntry, clamp_cell_coord};

#[derive(Debug, Clone)]
pub struct FrGrid2dState {
    pub(super) coincident_dist_sq: f64,
    pub(super) coincident_perturb_dist: f64,
    pub(super) x_buf: Vec<f64>,
    pub(super) y_buf: Vec<f64>,
    entries: Vec<GridEntry>,
    cells: Vec<GridCell>,
}

impl FrGrid2dState {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            coincident_dist_sq: 1e-24,
            coincident_perturb_dist: 1e-6,
            x_buf: vec![0.0; num_nodes],
            y_buf: vec![0.0; num_nodes],
            entries: Vec::new(),
            cells: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct FrGrid3dState {
    pub(super) coincident_dist_sq: f64,
    pub(super) coincident_perturb_dist: f64,
    pub(super) x_buf: Vec<f64>,
    pub(super) y_buf: Vec<f64>,
    pub(super) z_buf: Vec<f64>,
    entries: Vec<Grid3Entry>,
    cells: Vec<Grid3Cell>,
}

impl FrGrid3dState {
    pub(super) fn new(num_nodes: usize) -> Self {
        Self {
            coincident_dist_sq: 1e-24,
            coincident_perturb_dist: 1e-6,
            x_buf: vec![0.0; num_nodes],
            y_buf: vec![0.0; num_nodes],
            z_buf: vec![0.0; num_nodes],
            entries: Vec::new(),
            cells: Vec::new(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_grid_pair_2d(
    x_buf: &[f64],
    y_buf: &[f64],
    i: usize,
    j: usize,
    k_sq: f64,
    cutoff_sq: f64,
    coincident_dist_sq: f64,
    coincident_perturb_dist: f64,
    rng: &mut DeterministicRng,
) -> Option<(f64, f64)> {
    let dx = x_buf[i] - x_buf[j];
    let dy = y_buf[i] - y_buf[j];
    let d_sq = dx * dx + dy * dy;
    if d_sq >= cutoff_sq {
        return None;
    }
    if d_sq > coincident_dist_sq {
        let mult = k_sq / d_sq;
        Some((mult * dx, mult * dy))
    } else {
        let angle = rng.next_f64() * std::f64::consts::TAU;
        let mag = k_sq / coincident_perturb_dist;
        Some((mag * angle.cos(), mag * angle.sin()))
    }
}

#[inline]
fn add_pair_2d(disp: &mut ForceBufferMut<'_>, i: usize, j: usize, fx: f64, fy: f64) {
    match disp {
        ForceBufferMut::Soa2d { x, y } => {
            x[i] += fx;
            y[i] += fy;
            x[j] -= fx;
            y[j] -= fy;
        }
        ForceBufferMut::Interleaved { values, .. } => {
            values[2 * i] += fx;
            values[2 * i + 1] += fy;
            values[2 * j] -= fx;
            values[2 * j + 1] -= fy;
        }
        _ => {}
    }
}

pub(super) fn compute_grid_repulsion_2d(
    state: &mut FrGrid2dState,
    min_x: f64,
    min_y: f64,
    k: f64,
    rng: &mut DeterministicRng,
    mut disp: ForceBufferMut<'_>,
) -> CoreResult<()> {
    let n = state.x_buf.len();
    disp.validate_shape(n, 2, "compute_grid_repulsion_2d")?;
    if !matches!(
        disp,
        ForceBufferMut::Soa2d { .. } | ForceBufferMut::Interleaved { .. }
    ) {
        return Err(CoreError::invalid_input(
            "FrRepulsion<Grid, Layout2d> buffer layout mismatch",
        ));
    }

    let cell_size = 2.0 * k;
    let inv_cell = 1.0 / cell_size;
    let cutoff_sq = cell_size * cell_size;
    let k_sq = k * k;
    let coincident_dist_sq = state.coincident_dist_sq;
    let coincident_perturb_dist = state.coincident_perturb_dist;

    state.entries.clear();
    state.entries.reserve(n);
    for i in 0..n {
        let cx = clamp_cell_coord(((state.x_buf[i] - min_x) * inv_cell).floor());
        let cy = clamp_cell_coord(((state.y_buf[i] - min_y) * inv_cell).floor());
        state.entries.push(GridEntry { cy, cx, node: i });
    }
    state.entries.sort_unstable_by_key(|e| (e.cy, e.cx, e.node));

    state.cells.clear();
    let mut idx = 0usize;
    while idx < n {
        let cy = state.entries[idx].cy;
        let cx = state.entries[idx].cx;
        let start = idx;
        idx += 1;
        while idx < n && state.entries[idx].cy == cy && state.entries[idx].cx == cx {
            idx += 1;
        }
        state.cells.push(GridCell {
            cy,
            cx,
            start,
            end: idx,
        });
    }

    const HALF_NEIGHBOR_OFFSETS: [(i64, i64); 4] = [(0, 1), (1, -1), (1, 0), (1, 1)];
    let num_cells = state.cells.len();
    for c_idx in 0..num_cells {
        let cell = state.cells[c_idx];
        for p in cell.start..cell.end {
            let u = state.entries[p].node;
            for q in (p + 1)..cell.end {
                let v = state.entries[q].node;
                if let Some((fx, fy)) = eval_grid_pair_2d(
                    &state.x_buf,
                    &state.y_buf,
                    u,
                    v,
                    k_sq,
                    cutoff_sq,
                    coincident_dist_sq,
                    coincident_perturb_dist,
                    rng,
                ) {
                    add_pair_2d(&mut disp, u, v, fx, fy);
                }
            }
        }

        for &(dy, dx) in &HALF_NEIGHBOR_OFFSETS {
            let target_key = (cell.cy + dy, cell.cx + dx);
            if let Ok(nb_idx) = state
                .cells
                .binary_search_by_key(&target_key, |c| (c.cy, c.cx))
            {
                let nb = state.cells[nb_idx];
                for p in cell.start..cell.end {
                    let u = state.entries[p].node;
                    for q in nb.start..nb.end {
                        let v = state.entries[q].node;
                        if let Some((fx, fy)) = eval_grid_pair_2d(
                            &state.x_buf,
                            &state.y_buf,
                            u,
                            v,
                            k_sq,
                            cutoff_sq,
                            coincident_dist_sq,
                            coincident_perturb_dist,
                            rng,
                        ) {
                            add_pair_2d(&mut disp, u, v, fx, fy);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

const HALF_NEIGHBOR_OFFSETS_3D: [(i64, i64, i64); 13] = [
    (0, 0, 1),
    (0, 1, -1),
    (0, 1, 0),
    (0, 1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (1, 0, -1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
];

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_grid_pair_3d(
    x_buf: &[f64],
    y_buf: &[f64],
    z_buf: &[f64],
    i: usize,
    j: usize,
    k_sq: f64,
    cutoff_sq: f64,
    coincident_dist_sq: f64,
    coincident_perturb_dist: f64,
    rng: &mut DeterministicRng,
) -> Option<(f64, f64, f64)> {
    let dx = x_buf[i] - x_buf[j];
    let dy = y_buf[i] - y_buf[j];
    let dz = z_buf[i] - z_buf[j];
    let d_sq = dx * dx + dy * dy + dz * dz;
    if d_sq >= cutoff_sq {
        return None;
    }
    if d_sq > coincident_dist_sq {
        let mult = k_sq / d_sq;
        Some((mult * dx, mult * dy, mult * dz))
    } else {
        let rx = rng.next_f64() - 0.5;
        let ry = rng.next_f64() - 0.5;
        let rz = rng.next_f64() - 0.5;
        let norm = (rx * rx + ry * ry + rz * rz).sqrt();
        let mag = k_sq / coincident_perturb_dist;
        if norm > 1e-12 {
            let s = mag / norm;
            Some((s * rx, s * ry, s * rz))
        } else {
            Some((mag, 0.0, 0.0))
        }
    }
}

#[inline]
fn add_pair_3d(disp: &mut ForceBufferMut<'_>, i: usize, j: usize, fx: f64, fy: f64, fz: f64) {
    match disp {
        ForceBufferMut::Soa3d { x, y, z } => {
            x[i] += fx;
            y[i] += fy;
            z[i] += fz;
            x[j] -= fx;
            y[j] -= fy;
            z[j] -= fz;
        }
        ForceBufferMut::Interleaved { values, .. } => {
            values[3 * i] += fx;
            values[3 * i + 1] += fy;
            values[3 * i + 2] += fz;
            values[3 * j] -= fx;
            values[3 * j + 1] -= fy;
            values[3 * j + 2] -= fz;
        }
        _ => {}
    }
}

pub(super) fn compute_grid_repulsion_3d(
    state: &mut FrGrid3dState,
    min_x: f64,
    min_y: f64,
    min_z: f64,
    k: f64,
    rng: &mut DeterministicRng,
    mut disp: ForceBufferMut<'_>,
) -> CoreResult<()> {
    let n = state.x_buf.len();
    disp.validate_shape(n, 3, "compute_grid_repulsion_3d")?;
    if !matches!(
        disp,
        ForceBufferMut::Soa3d { .. } | ForceBufferMut::Interleaved { .. }
    ) {
        return Err(CoreError::invalid_input(
            "FrRepulsion<Grid, Layout3d> buffer layout mismatch",
        ));
    }

    let cell_size = 2.0 * k;
    let inv_cell = 1.0 / cell_size;
    let cutoff_sq = cell_size * cell_size;
    let k_sq = k * k;
    let coincident_dist_sq = state.coincident_dist_sq;
    let coincident_perturb_dist = state.coincident_perturb_dist;

    state.entries.clear();
    state.entries.reserve(n);
    for i in 0..n {
        let cx = clamp_cell_coord(((state.x_buf[i] - min_x) * inv_cell).floor());
        let cy = clamp_cell_coord(((state.y_buf[i] - min_y) * inv_cell).floor());
        let cz = clamp_cell_coord(((state.z_buf[i] - min_z) * inv_cell).floor());
        state.entries.push(Grid3Entry {
            cz,
            cy,
            cx,
            node: i,
        });
    }
    state
        .entries
        .sort_unstable_by_key(|e| (e.cz, e.cy, e.cx, e.node));

    state.cells.clear();
    let mut idx = 0usize;
    while idx < n {
        let cz = state.entries[idx].cz;
        let cy = state.entries[idx].cy;
        let cx = state.entries[idx].cx;
        let start = idx;
        idx += 1;
        while idx < n
            && state.entries[idx].cz == cz
            && state.entries[idx].cy == cy
            && state.entries[idx].cx == cx
        {
            idx += 1;
        }
        state.cells.push(Grid3Cell {
            cz,
            cy,
            cx,
            start,
            end: idx,
        });
    }

    let num_cells = state.cells.len();
    for c_idx in 0..num_cells {
        let cell = state.cells[c_idx];
        for p in cell.start..cell.end {
            let u = state.entries[p].node;
            for q in (p + 1)..cell.end {
                let v = state.entries[q].node;
                if let Some((fx, fy, fz)) = eval_grid_pair_3d(
                    &state.x_buf,
                    &state.y_buf,
                    &state.z_buf,
                    u,
                    v,
                    k_sq,
                    cutoff_sq,
                    coincident_dist_sq,
                    coincident_perturb_dist,
                    rng,
                ) {
                    add_pair_3d(&mut disp, u, v, fx, fy, fz);
                }
            }
        }

        for &(dz, dy, dx) in &HALF_NEIGHBOR_OFFSETS_3D {
            let target_key = (cell.cz + dz, cell.cy + dy, cell.cx + dx);
            if let Ok(nb_idx) = state
                .cells
                .binary_search_by_key(&target_key, |c| (c.cz, c.cy, c.cx))
            {
                let nb = state.cells[nb_idx];
                for p in cell.start..cell.end {
                    let u = state.entries[p].node;
                    for q in nb.start..nb.end {
                        let v = state.entries[q].node;
                        if let Some((fx, fy, fz)) = eval_grid_pair_3d(
                            &state.x_buf,
                            &state.y_buf,
                            &state.z_buf,
                            u,
                            v,
                            k_sq,
                            cutoff_sq,
                            coincident_dist_sq,
                            coincident_perturb_dist,
                            rng,
                        ) {
                            add_pair_3d(&mut disp, u, v, fx, fy, fz);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
