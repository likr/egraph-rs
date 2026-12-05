use egraph_core::{CoreError, CoreResult, Graph, VisitStamp};

/// Reusable zero-per-call-allocation Breadth-First Search workspace over [`Graph`].
#[derive(Debug, Clone)]
pub struct BfsWorkspace {
    visited: VisitStamp,
    visited_bits: Vec<u64>,
    queue: Vec<u32>,
}

impl BfsWorkspace {
    /// Creates a BFS workspace pre-sized for `num_nodes` vertices.
    pub fn new(num_nodes: usize) -> Self {
        Self {
            visited: VisitStamp::new(num_nodes),
            visited_bits: vec![0u64; (num_nodes + 63) >> 6],
            queue: Vec::with_capacity(num_nodes),
        }
    }

    /// Ensures internal scratch capacity covers at least `num_nodes` vertices and resets marks.
    pub fn ensure_capacity(&mut self, num_nodes: usize) {
        if self.visited.len() < num_nodes {
            self.visited.resize_and_clear(num_nodes);
        } else {
            self.visited.clear();
        }
        self.queue.clear();
        if self.queue.capacity() < num_nodes {
            self.queue.reserve(num_nodes - self.queue.capacity());
        }
    }

    /// Runs unweighted single-source BFS from `source`, writing hop distances into `dist_out`
    /// (`f64::INFINITY` for unreachable nodes) with zero heap allocations once sized.
    pub fn bfs_from<W>(
        &mut self,
        graph: &Graph<W>,
        source: usize,
        dist_out: &mut [f64],
    ) -> CoreResult<()> {
        self.bfs_from_scaled(graph, source, 1.0, dist_out)
    }

    /// Runs single-source BFS with uniform edge step `unit_edge_length` (`> 0`, finite).
    pub fn bfs_from_scaled<W>(
        &mut self,
        graph: &Graph<W>,
        source: usize,
        unit_edge_length: f64,
        dist_out: &mut [f64],
    ) -> CoreResult<()> {
        let n = graph.num_nodes();
        if dist_out.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                dist_out.len(),
                "BfsWorkspace::bfs_from::dist_out",
            ));
        }
        if source >= n {
            return Err(CoreError::index_out_of_bounds(
                source,
                n,
                "BfsWorkspace::bfs_from::source",
            ));
        }
        if !unit_edge_length.is_finite() {
            return Err(CoreError::non_finite(
                "BfsWorkspace::bfs_from_scaled::unit_edge_length",
            ));
        }
        if unit_edge_length <= 0.0 {
            return Err(CoreError::invalid_input(
                "unit_edge_length must be strictly positive",
            ));
        }

        self.ensure_capacity(n);
        dist_out.fill(f64::INFINITY);

        self.visited.mark(source);
        dist_out[source] = 0.0;
        self.queue.push(source as u32);

        let mut head = 0usize;
        while head < self.queue.len() {
            let u = self.queue[head] as usize;
            head += 1;
            let next_dist = dist_out[u] + unit_edge_length;
            for &v in graph.neighbors(u) {
                let vi = v as usize;
                if self.visited.visit(vi) {
                    dist_out[vi] = next_dist;
                    self.queue.push(v);
                }
            }
        }
        Ok(())
    }

    /// Runs unweighted single-source BFS from `source`, writing integer hop distances into
    /// `dist_out` (`u32::MAX` for unreachable nodes) with zero heap allocations once sized.
    pub fn bfs_from_u32<W>(
        &mut self,
        graph: &Graph<W>,
        source: usize,
        dist_out: &mut [u32],
    ) -> CoreResult<()> {
        let n = graph.num_nodes();
        if u32::try_from(n).is_err() {
            return Err(CoreError::invalid_csr("num_nodes exceeds u32::MAX"));
        }
        if dist_out.len() != n {
            return Err(CoreError::dimension_mismatch(
                n,
                dist_out.len(),
                "BfsWorkspace::bfs_from_u32::dist_out",
            ));
        }
        if source >= n {
            return Err(CoreError::index_out_of_bounds(
                source,
                n,
                "BfsWorkspace::bfs_from_u32::source",
            ));
        }

        self.queue.clear();
        if self.queue.capacity() < n {
            self.queue.reserve(n);
        }
        let words = (n + 63) >> 6;
        if self.visited_bits.len() < words {
            self.visited_bits.fill(0);
            self.visited_bits.resize(words, 0);
        } else {
            self.visited_bits[..words].fill(0);
        }
        dist_out.fill(u32::MAX);

        let indptr = graph.indptr();
        let indices = graph.indices();
        assert!(indptr.len() > n && self.queue.capacity() >= n && self.visited_bits.len() >= words);
        // SAFETY: `self.queue` has capacity `>= n` and each vertex `0..n` is enqueued at most
        // once via `visited_bits`; `dist_out` has len `n` and `indptr` has len `>= n + 1`.
        unsafe {
            let bits_ptr = self.visited_bits.as_mut_ptr();
            let q_ptr = self.queue.as_mut_ptr();
            let dist_ptr = dist_out.as_mut_ptr();
            let indptr_ptr = indptr.as_ptr();
            let indices_ptr = indices.as_ptr();

            *bits_ptr.add(source >> 6) |= 1u64 << (source & 63);
            *dist_ptr.add(source) = 0;
            *q_ptr = source as u32;
            let mut level_start = 0usize;
            let mut tail = 1usize;
            let mut next_dist = 1u32;
            while level_start < tail && tail < n {
                let level_end = tail;
                for pos in level_start..level_end {
                    let u = *q_ptr.add(pos) as usize;
                    let s = *indptr_ptr.add(u) as usize;
                    let e = *indptr_ptr.add(u + 1) as usize;
                    for &v in std::slice::from_raw_parts(indices_ptr.add(s), e - s) {
                        let vi = v as usize;
                        let word_ptr = bits_ptr.add(vi >> 6);
                        let mask = 1u64 << (vi & 63);
                        let w = *word_ptr;
                        if (w & mask) == 0 {
                            *word_ptr = w | mask;
                            *dist_ptr.add(vi) = next_dist;
                            *q_ptr.add(tail) = v;
                            tail += 1;
                            if tail == n {
                                break;
                            }
                        }
                    }
                    if tail == n {
                        break;
                    }
                }
                level_start = level_end;
                next_dist = next_dist.saturating_add(1);
            }
        }
        Ok(())
    }
}

impl Default for BfsWorkspace {
    fn default() -> Self {
        Self::new(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cycle_graph(n: usize) -> Graph<f64> {
        let mut edges = Vec::with_capacity(n);
        for u in 0..n {
            edges.push((u as u32, ((u + 1) % n) as u32));
        }
        Graph::from_unweighted_edges(n, &edges, false, false).expect("valid cycle graph")
    }

    #[test]
    fn bfs_u32_reuse_small_to_larger_graph_clears_visited_bits() {
        let g10 = cycle_graph(10);
        let g100 = cycle_graph(100);
        let mut ws = BfsWorkspace::new(10);
        let mut dist10 = vec![0u32; 10];
        ws.bfs_from_u32(&g10, 0, &mut dist10).unwrap();
        assert!(dist10.iter().all(|&d| d <= 5));

        let mut dist100 = vec![0u32; 100];
        ws.bfs_from_u32(&g100, 0, &mut dist100).unwrap();
        for (v, &d) in dist100.iter().enumerate() {
            let expected = v.min(100 - v) as u32;
            assert_eq!(d, expected, "mismatch at vertex {v}");
        }
    }
}
