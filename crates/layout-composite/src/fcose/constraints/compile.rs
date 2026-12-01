//! Alignment-collapsed meta-node DAG compilation and feasibility verification for `fCoSE`.

use std::collections::{BTreeMap, VecDeque};

use egraph_core::{CoreError, CoreResult};

use crate::compound::CompoundHierarchy;

#[inline]
pub(super) fn validate_simple_node(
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

pub(super) fn extract_non_trivial_groups(dag: &AxisDag) -> Vec<Vec<u32>> {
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

pub(super) fn compile_axis_dag(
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
