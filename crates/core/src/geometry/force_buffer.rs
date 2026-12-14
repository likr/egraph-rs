use crate::error::{CoreError, CoreResult};

/// Borrowed immutable view over per-node force, velocity, or gain buffers in native SoA or
/// row-major interleaved layout.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum ForceBufferRef<'a> {
    /// Two-dimensional structure-of-arrays buffer `(x, y)`.
    Soa2d { x: &'a [f64], y: &'a [f64] },
    /// Three-dimensional structure-of-arrays buffer `(x, y, z)`.
    Soa3d {
        x: &'a [f64],
        y: &'a [f64],
        z: &'a [f64],
    },
    /// Row-major interleaved buffer of length `num_nodes * dims`.
    Interleaved {
        values: &'a [f64],
        num_nodes: usize,
        dims: usize,
    },
}

/// Borrowed mutable view over per-node force, velocity, or gain buffers in native SoA or
/// row-major interleaved layout.
#[non_exhaustive]
#[derive(Debug)]
pub enum ForceBufferMut<'a> {
    /// Two-dimensional structure-of-arrays buffer `(x, y)`.
    Soa2d { x: &'a mut [f64], y: &'a mut [f64] },
    /// Three-dimensional structure-of-arrays buffer `(x, y, z)`.
    Soa3d {
        x: &'a mut [f64],
        y: &'a mut [f64],
        z: &'a mut [f64],
    },
    /// Row-major interleaved buffer of length `num_nodes * dims`.
    Interleaved {
        values: &'a mut [f64],
        num_nodes: usize,
        dims: usize,
    },
}

#[inline]
fn check_len(expected: usize, actual: usize, context: &'static str) -> CoreResult<()> {
    if actual != expected {
        return Err(CoreError::dimension_mismatch(expected, actual, context));
    }
    Ok(())
}

impl<'a> ForceBufferRef<'a> {
    /// Returns the number of vertices represented by this buffer view.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Soa2d { x, .. } | Self::Soa3d { x, .. } => x.len(),
            Self::Interleaved { num_nodes, .. } => *num_nodes,
        }
    }

    /// Returns the coordinate dimensionality of each vertex entry (`2`, `3`, or `dims`).
    #[inline]
    pub fn dims(&self) -> usize {
        match self {
            Self::Soa2d { .. } => 2,
            Self::Soa3d { .. } => 3,
            Self::Interleaved { dims, .. } => *dims,
        }
    }

    /// Returns `true` if the buffer view represents zero vertices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Validates that internal slice lengths match, `dims > 0`, `num_nodes * dims` does not
    /// overflow, and the vertex count equals `expected_nodes`.
    #[inline]
    pub fn validate_len(&self, expected_nodes: usize, context: &'static str) -> CoreResult<()> {
        match self {
            Self::Soa2d { x, y } => {
                check_len(expected_nodes, x.len(), context)?;
                check_len(expected_nodes, y.len(), context)
            }
            Self::Soa3d { x, y, z } => {
                check_len(expected_nodes, x.len(), context)?;
                check_len(expected_nodes, y.len(), context)?;
                check_len(expected_nodes, z.len(), context)
            }
            Self::Interleaved {
                values,
                num_nodes,
                dims,
            } => {
                if *dims == 0 {
                    return Err(CoreError::dimension_mismatch(1, 0, context));
                }
                check_len(expected_nodes, *num_nodes, context)?;
                let expected_total = num_nodes.checked_mul(*dims).ok_or_else(|| {
                    CoreError::dimension_mismatch(usize::MAX, values.len(), context)
                })?;
                check_len(expected_total, values.len(), context)
            }
        }
    }

    /// Validates both vertex count and coordinate dimensionality against `(expected_nodes, expected_dims)`.
    #[inline]
    pub fn validate_shape(
        &self,
        expected_nodes: usize,
        expected_dims: usize,
        context: &'static str,
    ) -> CoreResult<()> {
        self.validate_len(expected_nodes, context)?;
        check_len(expected_dims, self.dims(), context)
    }

    /// Returns `(x, y)` slices if this view uses [`ForceBufferRef::Soa2d`].
    #[inline]
    pub fn as_soa2d(&self) -> Option<(&'a [f64], &'a [f64])> {
        match self {
            Self::Soa2d { x, y } => Some((x, y)),
            _ => None,
        }
    }
}

impl<'a> ForceBufferMut<'a> {
    /// Returns the number of vertices represented by this buffer view.
    #[inline]
    pub fn len(&self) -> usize {
        self.as_ref().len()
    }

    /// Returns the coordinate dimensionality of each vertex entry (`2`, `3`, or `dims`).
    #[inline]
    pub fn dims(&self) -> usize {
        self.as_ref().dims()
    }

    /// Returns `true` if the buffer view represents zero vertices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Validates that internal slice lengths match, `dims > 0`, `num_nodes * dims` does not
    /// overflow, and the vertex count equals `expected_nodes`.
    #[inline]
    pub fn validate_len(&self, expected_nodes: usize, context: &'static str) -> CoreResult<()> {
        self.as_ref().validate_len(expected_nodes, context)
    }

    /// Validates both vertex count and coordinate dimensionality against `(expected_nodes, expected_dims)`.
    #[inline]
    pub fn validate_shape(
        &self,
        expected_nodes: usize,
        expected_dims: usize,
        context: &'static str,
    ) -> CoreResult<()> {
        self.as_ref()
            .validate_shape(expected_nodes, expected_dims, context)
    }

    /// Reborrows this mutable view with a shorter lifetime for repeated kernel calls.
    #[inline]
    pub fn reborrow(&mut self) -> ForceBufferMut<'_> {
        match self {
            Self::Soa2d { x, y } => ForceBufferMut::Soa2d { x, y },
            Self::Soa3d { x, y, z } => ForceBufferMut::Soa3d { x, y, z },
            Self::Interleaved {
                values,
                num_nodes,
                dims,
            } => ForceBufferMut::Interleaved {
                values,
                num_nodes: *num_nodes,
                dims: *dims,
            },
        }
    }

    /// Returns an immutable [`ForceBufferRef`] borrowing the underlying slices.
    #[inline]
    pub fn as_ref(&self) -> ForceBufferRef<'_> {
        match self {
            Self::Soa2d { x, y } => ForceBufferRef::Soa2d { x, y },
            Self::Soa3d { x, y, z } => ForceBufferRef::Soa3d { x, y, z },
            Self::Interleaved {
                values,
                num_nodes,
                dims,
            } => ForceBufferRef::Interleaved {
                values,
                num_nodes: *num_nodes,
                dims: *dims,
            },
        }
    }

    /// Fills all elements of the underlying buffer slices with `0.0`.
    #[inline]
    pub fn zero_fill(&mut self) {
        match self {
            Self::Soa2d { x, y } => {
                x.fill(0.0);
                y.fill(0.0);
            }
            Self::Soa3d { x, y, z } => {
                x.fill(0.0);
                y.fill(0.0);
                z.fill(0.0);
            }
            Self::Interleaved { values, .. } => values.fill(0.0),
        }
    }

    /// Returns `(x, y)` immutable slices if this view uses [`ForceBufferMut::Soa2d`].
    #[inline]
    pub fn as_soa2d(&self) -> Option<(&[f64], &[f64])> {
        self.as_ref().as_soa2d()
    }

    /// Returns `(x, y)` mutable slices if this view uses [`ForceBufferMut::Soa2d`].
    #[inline]
    pub fn as_soa2d_mut(&mut self) -> Option<(&mut [f64], &mut [f64])> {
        match self {
            Self::Soa2d { x, y } => Some((x, y)),
            _ => None,
        }
    }
}
