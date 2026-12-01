//! `fCoSE` simple-node constraint model ($C^f \cup C^a \cup C^r$), alignment-collapsed
//! meta-node DAG construction, cycle detection, and fixed-to-fixed feasibility validation.

use std::collections::{BTreeMap, VecDeque};

use egraph_core::{CoreError, CoreResult, Scalar};

use crate::compound::CompoundHierarchy;

/// Placement constraint set $C = C^f \cup C^a \cup C^r$ for simple nodes in `fCoSE`.
///
/// Constraints may target simple nodes only (`hierarchy.is_compound(u) == false`); targeting any
/// compound node (including empty compound nodes) is rejected fail-fast by [`Self::validate`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FcoseConstraints<S: Scalar = f64> {
    fixed: Vec<(u32, S, S)>,
    horizontal_alignments: Vec<Vec<u32>>,
    vertical_alignments: Vec<Vec<u32>>,
    relative_horizontal: Vec<(u32, u32, S)>,
    relative_vertical: Vec<(u32, u32, S)>,
}

impl<S: Scalar> Default for FcoseConstraints<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Scalar> FcoseConstraints<S> {
    /// Creates an empty [`FcoseConstraints`] set.
    #[inline]
    pub fn new() -> Self {
        Self {
            fixed: Vec::new(),
            horizontal_alignments: Vec::new(),
            vertical_alignments: Vec::new(),
            relative_horizontal: Vec::new(),
            relative_vertical: Vec::new(),
        }
    }

    /// Replaces fixed-node constraints `(node, x, y)`.
    #[must_use]
    pub fn with_fixed(mut self, fixed: &[(u32, S, S)]) -> Self {
        self.fixed = fixed.to_vec();
        self
    }

    /// Replaces horizontal alignment groups (each group shares equal `y`, length `>= 2`).
    #[must_use]
    pub fn with_horizontal_alignments(mut self, groups: &[Vec<u32>]) -> Self {
        self.horizontal_alignments = groups.to_vec();
        self
    }

    /// Replaces vertical alignment groups (each group shares equal `x`, length `>= 2`).
    #[must_use]
    pub fn with_vertical_alignments(mut self, groups: &[Vec<u32>]) -> Self {
        self.vertical_alignments = groups.to_vec();
        self
    }

    /// Replaces horizontal relative separation constraints `(left, right, gap)` enforcing
    /// `x[right] - x[left] >= gap > 0`.
    #[must_use]
    pub fn with_relative_horizontal(mut self, rel: &[(u32, u32, S)]) -> Self {
        self.relative_horizontal = rel.to_vec();
        self
    }

    /// Replaces vertical relative separation constraints `(top, bottom, gap)` enforcing
    /// `y[bottom] - y[top] >= gap > 0`.
    #[must_use]
    pub fn with_relative_vertical(mut self, rel: &[(u32, u32, S)]) -> Self {
        self.relative_vertical = rel.to_vec();
        self
    }

    /// Appends a single fixed-node constraint `(node, x, y)`.
    #[must_use]
    pub fn add_fixed(mut self, node: u32, x: S, y: S) -> Self {
        self.fixed.push((node, x, y));
        self
    }

    /// Appends a horizontal alignment group (equal `y`, length `>= 2`).
    #[must_use]
    pub fn add_horizontal_alignment(mut self, group: &[u32]) -> Self {
        self.horizontal_alignments.push(group.to_vec());
        self
    }

    /// Appends a vertical alignment group (equal `x`, length `>= 2`).
    #[must_use]
    pub fn add_vertical_alignment(mut self, group: &[u32]) -> Self {
        self.vertical_alignments.push(group.to_vec());
        self
    }

    /// Appends a horizontal relative separation constraint `x[right] - x[left] >= gap > 0`.
    #[must_use]
    pub fn add_relative_horizontal(mut self, left: u32, right: u32, gap: S) -> Self {
        self.relative_horizontal.push((left, right, gap));
        self
    }

    /// Appends a vertical relative separation constraint `y[bottom] - y[top] >= gap > 0`.
    #[must_use]
    pub fn add_relative_vertical(mut self, top: u32, bottom: u32, gap: S) -> Self {
        self.relative_vertical.push((top, bottom, gap));
        self
    }

    /// Returns the fixed-node constraints `(node, x, y)`.
    #[inline]
    pub fn fixed(&self) -> &[(u32, S, S)] {
        &self.fixed
    }

    /// Returns the horizontal alignment groups (equal `y`).
    #[inline]
    pub fn horizontal_alignments(&self) -> &[Vec<u32>] {
        &self.horizontal_alignments
    }

    /// Returns the vertical alignment groups (equal `x`).
    #[inline]
    pub fn vertical_alignments(&self) -> &[Vec<u32>] {
        &self.vertical_alignments
    }

    /// Returns the horizontal relative constraints `(left, right, gap)`.
    #[inline]
    pub fn relative_horizontal(&self) -> &[(u32, u32, S)] {
        &self.relative_horizontal
    }

    /// Returns the vertical relative constraints `(top, bottom, gap)`.
    #[inline]
    pub fn relative_vertical(&self) -> &[(u32, u32, S)] {
        &self.relative_vertical
    }

    /// Returns `true` if no constraints of any kind are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fixed.is_empty()
            && self.horizontal_alignments.is_empty()
            && self.vertical_alignments.is_empty()
            && self.relative_horizontal.is_empty()
            && self.relative_vertical.is_empty()
    }

    /// Validates all constraints against `hierarchy` (checking bounds, simple-node targets,
    /// finiteness, positive gaps, fixed/alignment conflicts, DAG acyclicity of $D^h$ and $D^v$,
    /// and fixed-to-fixed DAG longest-path feasibility).
    pub fn validate(&self, hierarchy: &CompoundHierarchy) -> CoreResult<()> {
        let _ = self.validate_and_compile(hierarchy)?;
        Ok(())
    }

    pub(crate) fn validate_and_compile(
        &self,
        hierarchy: &CompoundHierarchy,
    ) -> CoreResult<CompiledConstraints> {
        let n = hierarchy.num_nodes();
        let mut is_fixed = vec![false; n];
        let mut fixed_xy = vec![(0.0_f64, 0.0_f64); n];
        let mut fixed_list = Vec::new();

        for &(u, x, y) in &self.fixed {
            validate_simple_node(u, hierarchy, "FcoseConstraints::fixed")?;
            if !x.is_finite() || !y.is_finite() {
                return Err(CoreError::non_finite("FcoseConstraints::fixed"));
            }
            let xf = x.to_f64();
            let yf = y.to_f64();
            let ui = u as usize;
            if is_fixed[ui] {
                if fixed_xy[ui] != (xf, yf) {
                    return Err(CoreError::invalid_input(format!(
                        "conflicting fixed targets for node {u}"
                    )));
                }
            } else {
                is_fixed[ui] = true;
                fixed_xy[ui] = (xf, yf);
                fixed_list.push((u, xf, yf));
            }
        }

        // Validate alignments and relative constraints before building meta-node DAGs.
        let mut rel_h = Vec::with_capacity(self.relative_horizontal.len());
        for &(u, v, gap) in &self.relative_horizontal {
            validate_simple_node(u, hierarchy, "FcoseConstraints::relative_horizontal")?;
            validate_simple_node(v, hierarchy, "FcoseConstraints::relative_horizontal")?;
            if !gap.is_finite() {
                return Err(CoreError::non_finite(
                    "FcoseConstraints::relative_horizontal",
                ));
            }
            let gf = gap.to_f64();
            if gf <= 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "relative_horizontal gap must be > 0, got {gf}"
                )));
            }
            rel_h.push((u, v, gf));
        }

        let mut rel_v = Vec::with_capacity(self.relative_vertical.len());
        for &(u, v, gap) in &self.relative_vertical {
            validate_simple_node(u, hierarchy, "FcoseConstraints::relative_vertical")?;
            validate_simple_node(v, hierarchy, "FcoseConstraints::relative_vertical")?;
            if !gap.is_finite() {
                return Err(CoreError::non_finite("FcoseConstraints::relative_vertical"));
            }
            let gf = gap.to_f64();
            if gf <= 0.0 {
                return Err(CoreError::invalid_input(format!(
                    "relative_vertical gap must be > 0, got {gf}"
                )));
            }
            rel_v.push((u, v, gf));
        }

        // Vertical alignments share x-coordinates -> collapsed into meta-nodes of D^h.
        let dag_h = compile_axis_dag(
            n,
            hierarchy,
            &self.vertical_alignments,
            &rel_h,
            &is_fixed,
            &fixed_xy,
            true,
        )?;
        // Horizontal alignments share y-coordinates -> collapsed into meta-nodes of D^v.
        let dag_v = compile_axis_dag(
            n,
            hierarchy,
            &self.horizontal_alignments,
            &rel_v,
            &is_fixed,
            &fixed_xy,
            false,
        )?;

        Ok(CompiledConstraints {
            fixed: fixed_list,
            is_fixed,
            h_align_groups: extract_non_trivial_groups(&dag_v),
            v_align_groups: extract_non_trivial_groups(&dag_h),
            rel_h,
            rel_v,
            dag_h,
            dag_v,
        })
    }
}

#[inline]
fn validate_simple_node(
    u: u32,
    hierarchy: &CompoundHierarchy,
    ctx: &'static str,
) -> CoreResult<()> {
    let n = hierarchy.num_nodes();
    if (u as usize) >= n {
        return Err(CoreError::index_out_of_bounds(u as usize, n, ctx));
    }
    if hierarchy.is_compound(u) {
        return Err(CoreError::invalid_input(format!(
            "fCoSE constraints cannot target compound node {u}"
        )));
    }
    Ok(())
}

fn extract_non_trivial_groups(dag: &AxisDag) -> Vec<Vec<u32>> {
    dag.members
        .iter()
        .filter(|m| m.len() >= 2)
        .cloned()
        .collect()
}

#[derive(Debug, Clone)]
pub(crate) struct AxisDag {
    pub(crate) num_meta: usize,
    pub(crate) members: Vec<Vec<u32>>,
    pub(crate) fixed_coord: Vec<Option<f64>>,
    pub(crate) preds: Vec<Vec<(u32, f64)>>,
    pub(crate) succs: Vec<Vec<(u32, f64)>>,
    pub(crate) active_topo_order: Vec<u32>,
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledConstraints {
    pub(crate) fixed: Vec<(u32, f64, f64)>,
    pub(crate) is_fixed: Vec<bool>,
    pub(crate) h_align_groups: Vec<Vec<u32>>,
    pub(crate) v_align_groups: Vec<Vec<u32>>,
    pub(crate) rel_h: Vec<(u32, u32, f64)>,
    pub(crate) rel_v: Vec<(u32, u32, f64)>,
    pub(crate) dag_h: AxisDag,
    pub(crate) dag_v: AxisDag,
}

struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).map(|i| i as u32).collect(),
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb as usize] = ra;
            } else {
                self.parent[ra as usize] = rb;
            }
        }
    }
}

fn compile_axis_dag(
    n: usize,
    hierarchy: &CompoundHierarchy,
    align_groups: &[Vec<u32>],
    rel_edges: &[(u32, u32, f64)],
    is_fixed: &[bool],
    fixed_xy: &[(f64, f64)],
    is_horizontal_axis: bool,
) -> CoreResult<AxisDag> {
    let ctx = if is_horizontal_axis {
        "FcoseConstraints::vertical_alignments"
    } else {
        "FcoseConstraints::horizontal_alignments"
    };
    let axis_name = if is_horizontal_axis {
        "horizontal"
    } else {
        "vertical"
    };

    let mut uf = UnionFind::new(n);
    for group in align_groups {
        if group.len() < 2 {
            return Err(CoreError::invalid_input(format!(
                "{ctx}: alignment group must contain at least 2 nodes"
            )));
        }
        for &u in group {
            validate_simple_node(u, hierarchy, ctx)?;
        }
        let first = group[0];
        for &u in &group[1..] {
            uf.union(first, u);
        }
    }

    let mut root_to_meta = vec![u32::MAX; n];
    let mut meta_of = vec![0u32; n];
    let mut members: Vec<Vec<u32>> = Vec::new();
    let mut fixed_coord: Vec<Option<f64>> = Vec::new();

    for u in 0..n {
        let root = uf.find(u as u32) as usize;
        let mid = if root_to_meta[root] == u32::MAX {
            let id = members.len() as u32;
            root_to_meta[root] = id;
            members.push(Vec::new());
            fixed_coord.push(None);
            id
        } else {
            root_to_meta[root]
        };
        meta_of[u] = mid;
        let mi = mid as usize;
        members[mi].push(u as u32);
        if is_fixed[u] {
            let coord = if is_horizontal_axis {
                fixed_xy[u].0
            } else {
                fixed_xy[u].1
            };
            if let Some(prev) = fixed_coord[mi] {
                if prev != coord {
                    return Err(CoreError::invalid_input(format!(
                        "conflicting fixed coordinates in {axis_name} alignment equivalence class"
                    )));
                }
            } else {
                fixed_coord[mi] = Some(coord);
            }
        }
    }

    let num_meta = members.len();
    let mut edge_map: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    for &(u, v, gap) in rel_edges {
        let mu = meta_of[u as usize];
        let mv = meta_of[v as usize];
        if mu == mv {
            return Err(CoreError::invalid_input(format!(
                "self-loop or alignment conflict on {axis_name} relative constraint ({u}, {v})"
            )));
        }
        edge_map
            .entry((mu, mv))
            .and_modify(|g| {
                if gap > *g {
                    *g = gap;
                }
            })
            .or_insert(gap);
    }

    let mut preds = vec![Vec::new(); num_meta];
    let mut succs = vec![Vec::new(); num_meta];
    let mut in_deg = vec![0usize; num_meta];
    for ((mu, mv), gap) in edge_map {
        succs[mu as usize].push((mv, gap));
        preds[mv as usize].push((mu, gap));
        in_deg[mv as usize] += 1;
    }

    let mut queue = VecDeque::new();
    for (m, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            queue.push_back(m as u32);
        }
    }

    let mut topo_order = Vec::with_capacity(num_meta);
    while let Some(m) = queue.pop_front() {
        topo_order.push(m);
        for &(succ, _) in &succs[m as usize] {
            let si = succ as usize;
            in_deg[si] -= 1;
            if in_deg[si] == 0 {
                queue.push_back(succ);
            }
        }
    }

    if topo_order.len() != num_meta {
        return Err(CoreError::invalid_input(format!(
            "cycle detected in {axis_name} relative/alignment constraint DAG"
        )));
    }

    // Validate fixed-to-fixed DAG longest-path feasibility.
    let mut lb = vec![f64::NEG_INFINITY; num_meta];
    for &m in &topo_order {
        let mi = m as usize;
        let mut incoming = f64::NEG_INFINITY;
        for &(pred, gap) in &preds[mi] {
            let p_lb = lb[pred as usize];
            if p_lb.is_finite() {
                let cand = p_lb + gap;
                if cand > incoming {
                    incoming = cand;
                }
            }
        }
        if let Some(fx) = fixed_coord[mi] {
            if incoming.is_finite() {
                let tol = 1e-12 * (1.0 + incoming.abs().max(fx.abs()));
                if fx + tol < incoming {
                    return Err(CoreError::invalid_input(format!(
                        "infeasible fixed-to-fixed {axis_name} DAG constraint: required >= {incoming}, fixed at {fx}"
                    )));
                }
            }
            lb[mi] = fx;
        } else {
            lb[mi] = incoming;
        }
    }

    let active_topo_order: Vec<u32> = topo_order
        .into_iter()
        .filter(|&m| {
            let mi = m as usize;
            members[mi].len() >= 2
                || !preds[mi].is_empty()
                || !succs[mi].is_empty()
                || fixed_coord[mi].is_some()
        })
        .collect();

    Ok(AxisDag {
        num_meta,
        members,
        fixed_coord,
        preds,
        succs,
        active_topo_order,
    })
}
