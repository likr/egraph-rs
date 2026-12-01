//! Per-node rectangular dimensions, compound padding, and bottom-up bounding rectangles.

use egraph_core::{CoreError, CoreResult, Scalar};

use super::CompoundHierarchy;

#[inline]
fn validate_non_negative<S: Scalar>(val: S, ctx: &'static str) -> CoreResult<()> {
    if !val.is_finite() {
        return Err(CoreError::non_finite(ctx));
    }
    if val < S::ZERO {
        return Err(CoreError::invalid_input(format!(
            "{ctx}: value must be non-negative"
        )));
    }
    Ok(())
}

/// Axis-aligned bounding rectangle of a simple or compound vertex in `CoSE` / `fCoSE`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CompoundRect<S: Scalar = f64> {
    center_x: S,
    center_y: S,
    width: S,
    height: S,
}

impl<S: Scalar> CompoundRect<S> {
    #[inline]
    pub(crate) fn new(center_x: S, center_y: S, width: S, height: S) -> Self {
        Self {
            center_x,
            center_y,
            width,
            height,
        }
    }

    #[inline]
    pub(crate) fn zero() -> Self {
        Self {
            center_x: S::ZERO,
            center_y: S::ZERO,
            width: S::ZERO,
            height: S::ZERO,
        }
    }

    /// Returns the horizontal center coordinate of the rectangle.
    #[inline]
    pub fn center_x(&self) -> S {
        self.center_x
    }

    /// Returns the vertical center coordinate of the rectangle.
    #[inline]
    pub fn center_y(&self) -> S {
        self.center_y
    }

    /// Returns the full width of the rectangle.
    #[inline]
    pub fn width(&self) -> S {
        self.width
    }

    /// Returns the full height of the rectangle.
    #[inline]
    pub fn height(&self) -> S {
        self.height
    }

    /// Returns the minimum x-coordinate (`center_x - 0.5 * width`).
    #[inline]
    pub fn min_x(&self) -> S {
        S::from_f64(self.center_x.to_f64() - 0.5 * self.width.to_f64())
    }

    /// Returns the maximum x-coordinate (`center_x + 0.5 * width`).
    #[inline]
    pub fn max_x(&self) -> S {
        S::from_f64(self.center_x.to_f64() + 0.5 * self.width.to_f64())
    }

    /// Returns the minimum y-coordinate (`center_y - 0.5 * height`).
    #[inline]
    pub fn min_y(&self) -> S {
        S::from_f64(self.center_y.to_f64() - 0.5 * self.height.to_f64())
    }

    /// Returns the maximum y-coordinate (`center_y + 0.5 * height`).
    #[inline]
    pub fn max_y(&self) -> S {
        S::from_f64(self.center_y.to_f64() + 0.5 * self.height.to_f64())
    }
}

/// Configured initial node dimensions and compound margin padding for `CoSE` and `fCoSE`.
///
/// Simple nodes and childless compound nodes retain their configured `(width, height)`.
/// Zero-area simple nodes (`width == 0 || height == 0`) are permitted. Non-empty compound nodes
/// dynamically resize bottom-up from their children's bounding boxes plus `padding` on every side.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CompoundNodeBounds<S: Scalar = f64> {
    widths: Vec<S>,
    heights: Vec<S>,
    padding: S,
}

impl<S: Scalar> CompoundNodeBounds<S> {
    /// Returns the canonical default node width (`30.0`).
    #[inline]
    pub const fn default_node_width() -> f64 {
        30.0
    }

    /// Returns the canonical default node height (`30.0`).
    #[inline]
    pub const fn default_node_height() -> f64 {
        30.0
    }

    /// Returns the canonical default compound interior padding (`10.0`).
    #[inline]
    pub const fn default_padding() -> f64 {
        10.0
    }

    /// Creates node bounds for `num_nodes` vertices using the canonical default node
    /// dimensions (`30.0` x `30.0`) and default compound padding (`10.0`).
    pub fn default_extents(num_nodes: usize) -> CoreResult<Self> {
        Self::uniform(
            num_nodes,
            S::from_f64(Self::default_node_width()),
            S::from_f64(Self::default_node_height()),
        )
    }

    /// Creates uniform `(width, height)` node bounds for `num_nodes` vertices with default
    /// compound padding (`10.0`).
    pub fn uniform(num_nodes: usize, width: S, height: S) -> CoreResult<Self> {
        validate_non_negative(width, "CompoundNodeBounds::uniform::width")?;
        validate_non_negative(height, "CompoundNodeBounds::uniform::height")?;
        Ok(Self {
            widths: vec![width; num_nodes],
            heights: vec![height; num_nodes],
            padding: S::from_f64(Self::default_padding()),
        })
    }

    /// Creates node bounds from explicit per-node `widths` and `heights` slices with default
    /// compound padding (`10.0`).
    pub fn from_dimensions(widths: &[S], heights: &[S]) -> CoreResult<Self> {
        if widths.len() != heights.len() {
            return Err(CoreError::dimension_mismatch(
                widths.len(),
                heights.len(),
                "CompoundNodeBounds::from_dimensions",
            ));
        }
        for &w in widths {
            validate_non_negative(w, "CompoundNodeBounds::widths")?;
        }
        for &h in heights {
            validate_non_negative(h, "CompoundNodeBounds::heights")?;
        }
        Ok(Self {
            widths: widths.to_vec(),
            heights: heights.to_vec(),
            padding: S::from_f64(Self::default_padding()),
        })
    }

    /// Sets the compound interior padding added on all four sides (`default: 10.0`).
    #[must_use]
    #[inline]
    pub fn with_padding(mut self, padding: S) -> Self {
        self.padding = padding;
        self
    }

    /// Validates and updates the compound interior padding, rolling back on error.
    pub fn set_padding(&mut self, padding: S) -> CoreResult<&mut Self> {
        validate_non_negative(padding, "CompoundNodeBounds::padding")?;
        self.padding = padding;
        Ok(self)
    }

    /// Validates that all stored dimensions and padding are finite and non-negative.
    pub fn validate(&self) -> CoreResult<()> {
        if self.widths.len() != self.heights.len() {
            return Err(CoreError::dimension_mismatch(
                self.widths.len(),
                self.heights.len(),
                "CompoundNodeBounds::validate",
            ));
        }
        for &w in &self.widths {
            validate_non_negative(w, "CompoundNodeBounds::widths")?;
        }
        for &h in &self.heights {
            validate_non_negative(h, "CompoundNodeBounds::heights")?;
        }
        validate_non_negative(self.padding, "CompoundNodeBounds::padding")
    }

    /// Returns the number of vertices covered by these bounds.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.widths.len()
    }

    /// Returns the configured per-node widths.
    #[inline]
    pub fn widths(&self) -> &[S] {
        &self.widths
    }

    /// Returns the configured per-node heights.
    #[inline]
    pub fn heights(&self) -> &[S] {
        &self.heights
    }

    /// Returns the configured compound interior padding.
    #[inline]
    pub fn padding(&self) -> S {
        self.padding
    }
}

/// Recomputes `rects` (and compound center coordinates in `x`, `y`) bottom-up in post-order.
pub(crate) fn update_compound_bounds_bottom_up<S: Scalar>(
    hierarchy: &CompoundHierarchy,
    bounds: &CompoundNodeBounds<S>,
    x: &mut [S],
    y: &mut [S],
    rects: &mut [CompoundRect<S>],
) -> CoreResult<()> {
    let n = hierarchy.num_nodes();
    let widths = bounds.widths();
    let heights = bounds.heights();
    let pad = bounds.padding().to_f64();

    for u in 0..n {
        if hierarchy.children(Some(u as u32)).is_empty() {
            rects[u] = CompoundRect::new(x[u], y[u], widths[u], heights[u]);
        }
    }

    for &p in hierarchy.non_empty_compounds_post_order() {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &c in hierarchy.children(Some(p)) {
            let r = &rects[c as usize];
            let cx = r.center_x.to_f64();
            let cy = r.center_y.to_f64();
            let hw = 0.5 * r.width.to_f64();
            let hh = 0.5 * r.height.to_f64();
            min_x = min_x.min(cx - hw);
            max_x = max_x.max(cx + hw);
            min_y = min_y.min(cy - hh);
            max_y = max_y.max(cy + hh);
        }
        let cx_f = 0.5 * (min_x + max_x);
        let cy_f = 0.5 * (min_y + max_y);
        let w_f = (max_x - min_x) + 2.0 * pad;
        let h_f = (max_y - min_y) + 2.0 * pad;

        let cx = S::from_f64(cx_f);
        let cy = S::from_f64(cy_f);
        let w = S::from_f64(w_f);
        let h = S::from_f64(h_f);
        if !cx.is_finite() || !cy.is_finite() || !w.is_finite() || !h.is_finite() {
            return Err(CoreError::numerical_breakdown(
                "compound bounding rectangle overflowed output scalar",
            ));
        }

        let pi = p as usize;
        x[pi] = cx;
        y[pi] = cy;
        rects[pi] = CompoundRect::new(cx, cy, w, h);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::CompoundNodeBounds;

    #[test]
    fn default_accessors_and_extents() {
        assert_eq!(CompoundNodeBounds::<f64>::default_node_width(), 30.0);
        assert_eq!(CompoundNodeBounds::<f64>::default_node_height(), 30.0);
        assert_eq!(CompoundNodeBounds::<f64>::default_padding(), 10.0);

        let b0 = CompoundNodeBounds::<f64>::default_extents(0).expect("empty bounds");
        assert_eq!(b0.num_nodes(), 0);
        assert!(b0.widths().is_empty());
        assert!(b0.heights().is_empty());
        assert_eq!(b0.padding(), 10.0);
        assert!(b0.validate().is_ok());

        let b3 = CompoundNodeBounds::<f64>::default_extents(3).expect("f64 bounds");
        assert_eq!(b3.num_nodes(), 3);
        assert_eq!(b3.widths(), &[30.0, 30.0, 30.0]);
        assert_eq!(b3.heights(), &[30.0, 30.0, 30.0]);
        assert_eq!(b3.padding(), 10.0);
        assert!(b3.validate().is_ok());

        let b_f32 = CompoundNodeBounds::<f32>::default_extents(2).expect("f32 bounds");
        assert_eq!(b_f32.widths(), &[30.0_f32, 30.0_f32]);
        assert_eq!(b_f32.heights(), &[30.0_f32, 30.0_f32]);
        assert_eq!(b_f32.padding(), 10.0_f32);
        assert!(b_f32.validate().is_ok());

        let b_dim = CompoundNodeBounds::from_dimensions(&[12.0, 18.0], &[8.0, 16.0]).unwrap();
        assert_eq!(
            b_dim.padding(),
            CompoundNodeBounds::<f64>::default_padding()
        );
    }
}
