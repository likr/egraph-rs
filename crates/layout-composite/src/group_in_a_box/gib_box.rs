/// Axis-aligned cluster bounding box produced by [`GroupInABoxSolver`](super::GroupInABoxSolver).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GibBox {
    /// Original cluster label assigned to this box.
    pub cluster_id: u32,
    /// Minimum x-coordinate of the box.
    pub x_min: f64,
    /// Maximum x-coordinate of the box.
    pub x_max: f64,
    /// Minimum y-coordinate of the box.
    pub y_min: f64,
    /// Maximum y-coordinate of the box.
    pub y_max: f64,
    /// Number of vertices in this cluster.
    pub node_count: usize,
    /// Positive weight used to size this box's area.
    pub weight: f64,
}

impl GibBox {
    /// Replaces `cluster_id` on this [`GibBox`].
    #[inline]
    pub fn with_cluster_id(mut self, cluster_id: u32) -> Self {
        self.cluster_id = cluster_id;
        self
    }

    /// Replaces `x_min` on this [`GibBox`].
    #[inline]
    pub fn with_x_min(mut self, x_min: f64) -> Self {
        self.x_min = x_min;
        self
    }

    /// Replaces `x_max` on this [`GibBox`].
    #[inline]
    pub fn with_x_max(mut self, x_max: f64) -> Self {
        self.x_max = x_max;
        self
    }

    /// Replaces `y_min` on this [`GibBox`].
    #[inline]
    pub fn with_y_min(mut self, y_min: f64) -> Self {
        self.y_min = y_min;
        self
    }

    /// Replaces `y_max` on this [`GibBox`].
    #[inline]
    pub fn with_y_max(mut self, y_max: f64) -> Self {
        self.y_max = y_max;
        self
    }

    /// Replaces `node_count` on this [`GibBox`].
    #[inline]
    pub fn with_node_count(mut self, node_count: usize) -> Self {
        self.node_count = node_count;
        self
    }

    /// Replaces `weight` on this [`GibBox`].
    #[inline]
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }
}
