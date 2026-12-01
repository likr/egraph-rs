//! `fCoSE` simple-node constraint model ($C^f \cup C^a \cup C^r$), alignment-collapsed
//! meta-node DAG construction, cycle detection, and fixed-to-fixed feasibility validation.

mod compile;
#[cfg(test)]
mod tests;

use egraph_core::{CoreError, CoreResult, Scalar};

use crate::compound::CompoundHierarchy;

pub(crate) use compile::{AxisDag, CompiledConstraints};
use compile::{compile_axis_dag, extract_non_trivial_groups, validate_simple_node};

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
