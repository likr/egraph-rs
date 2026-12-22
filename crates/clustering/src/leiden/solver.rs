use std::collections::VecDeque;

use egraph_core::{CoreError, CoreResult, DeterministicRng, EdgeWeight, Graph};

use super::config::{LeidenConfig, LeidenObjective, LeidenResult};
use super::level_graph::{LeidenLevelGraph, canonicalize_labels};
use super::local_move::move_nodes_fast;
use super::refine::refine_partition;

/// Splits any disconnected community into its positive-weight connected components in $O(V + E)$
/// and returns the canonical community count `0..num_communities`.
fn split_disconnected_communities<W: EdgeWeight>(graph: &Graph<W>, labels: &mut [u32]) -> usize {
    let n = graph.num_nodes();
    if n == 0 {
        return 0;
    }

    let mut visited = vec![false; n];
    let mut new_labels = vec![0u32; n];
    let mut next_comm = 0u32;
    let mut queue = VecDeque::new();
    let weights = graph.weights();

    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let target_label = labels[start];
        let comp_id = next_comm;
        next_comm += 1;
        new_labels[start] = comp_id;
        queue.push_back(start as u32);

        while let Some(u_u32) = queue.pop_front() {
            let u = u_u32 as usize;
            let row_start = graph.indptr()[u] as usize;
            let row_end = graph.indptr()[u + 1] as usize;
            for pos in row_start..row_end {
                if let Some(ws) = weights
                    && ws[pos].weight_to_f64() <= 0.0
                {
                    continue;
                }
                let v = graph.indices()[pos] as usize;
                if !visited[v] && labels[v] == target_label {
                    visited[v] = true;
                    new_labels[v] = comp_id;
                    queue.push_back(v as u32);
                }
            }
        }
    }

    labels.copy_from_slice(&new_labels);
    next_comm as usize
}

/// Computes exact `(quality, modularity)` directly on the base graph for canonical `labels`.
fn evaluate_base_partition<W: EdgeWeight>(
    graph: &Graph<W>,
    labels: &[u32],
    num_communities: usize,
    objective: LeidenObjective,
    resolution: f64,
) -> (f64, f64) {
    let n = graph.num_nodes();
    let mut sigma_in = vec![0.0_f64; num_communities];
    let mut sigma_tot = vec![0.0_f64; num_communities];
    let mut comm_counts = vec![0usize; num_communities];
    let mut total_weight_2m = 0.0_f64;

    if let Some(ws) = graph.weights() {
        for u in 0..n {
            let cu = labels[u] as usize;
            comm_counts[cu] += 1;
            let start = graph.indptr()[u] as usize;
            let end = graph.indptr()[u + 1] as usize;
            for pos in start..end {
                let wf = ws[pos].weight_to_f64();
                sigma_tot[cu] += wf;
                total_weight_2m += wf;
                if labels[graph.indices()[pos] as usize] as usize == cu {
                    sigma_in[cu] += wf;
                }
            }
        }
    } else {
        for u in 0..n {
            let cu = labels[u] as usize;
            comm_counts[cu] += 1;
            let start = graph.indptr()[u] as usize;
            let end = graph.indptr()[u + 1] as usize;
            let deg = (end - start) as f64;
            sigma_tot[cu] += deg;
            total_weight_2m += deg;
            for pos in start..end {
                if labels[graph.indices()[pos] as usize] as usize == cu {
                    sigma_in[cu] += 1.0;
                }
            }
        }
    }

    let modularity = if total_weight_2m <= 0.0 {
        0.0
    } else {
        let mut q = 0.0_f64;
        for c in 0..num_communities {
            let st = sigma_tot[c];
            if st > 0.0 || sigma_in[c] > 0.0 {
                q += (sigma_in[c] / total_weight_2m) - (st / total_weight_2m).powi(2);
            }
        }
        q
    };

    let quality = match objective {
        LeidenObjective::Modularity => {
            if total_weight_2m <= 0.0 {
                0.0
            } else {
                let mut q_gamma = 0.0_f64;
                for c in 0..num_communities {
                    let st = sigma_tot[c];
                    if st > 0.0 || sigma_in[c] > 0.0 {
                        q_gamma += (sigma_in[c] / total_weight_2m)
                            - resolution * (st / total_weight_2m).powi(2);
                    }
                }
                q_gamma
            }
        }
        LeidenObjective::Cpm => {
            let mut h = 0.0_f64;
            for c in 0..num_communities {
                let sz = comm_counts[c] as f64;
                h += 0.5 * sigma_in[c] - resolution * (sz * (sz - 1.0) * 0.5);
            }
            h
        }
    };

    (quality, modularity)
}

/// Runs multi-level Leiden community detection on an undirected [`Graph`] following
/// Traag, Waltman, and van Eck (2019), Algorithm A.2.
///
/// Supports both [`LeidenObjective::Modularity`] and [`LeidenObjective::Cpm`], guarantees that
/// every returned community's positive-weight induced subgraph is internally connected, and
/// returns canonical `0..num_communities` labels in first-appearance vertex order.
pub fn leiden<W: EdgeWeight>(graph: &Graph<W>, config: &LeidenConfig) -> CoreResult<LeidenResult> {
    if graph.is_directed() {
        return Err(CoreError::invalid_input(
            "leiden requires an undirected graph",
        ));
    }
    config.validate()?;

    let n = graph.num_nodes();
    if n == 0 {
        return Ok(LeidenResult {
            labels: Vec::new(),
            num_communities: 0,
            quality: 0.0,
            modularity: 0.0,
            passes: 0,
            converged: true,
        });
    }

    let base_level = LeidenLevelGraph::from_csr(graph, config.objective)?;
    let mut best_labels: Vec<u32> = (0..n as u32).collect();

    if base_level.total_weight_2m <= 0.0 {
        return Ok(LeidenResult {
            labels: best_labels,
            num_communities: n,
            quality: 0.0,
            modularity: 0.0,
            passes: 0,
            converged: true,
        });
    }

    let gamma_eff = match config.objective {
        LeidenObjective::Modularity => config.resolution / base_level.total_weight_2m,
        LeidenObjective::Cpm => config.resolution,
    };
    if !gamma_eff.is_finite() {
        return Err(CoreError::numerical_breakdown(
            "effective resolution overflows f64",
        ));
    }
    let pos_half_edges = base_level.weights.iter().filter(|&&w| w > 0.0).count();
    let w_bar = if pos_half_edges > 0 {
        base_level.total_weight_2m / (pos_half_edges as f64)
    } else {
        1.0
    };
    // Scale refinement temperature and CPM gain threshold by mean edge weight so
    // softmax probabilities and outer convergence checks stay invariant under w -> alpha * w (T63).
    let randomness_eff = config.randomness * w_bar;
    if !randomness_eff.is_finite() || randomness_eff <= 0.0 {
        return Err(CoreError::numerical_breakdown(
            "effective randomness underflows or overflows f64",
        ));
    }
    let min_quality_gain_eff = match config.objective {
        LeidenObjective::Modularity => config.min_quality_gain,
        LeidenObjective::Cpm => config.min_quality_gain * w_bar,
    };

    let mut rng = DeterministicRng::from_seed_u64(config.seed);
    let mut best_quality =
        base_level.evaluate_quality(&best_labels, n, config.objective, config.resolution);
    if !best_quality.is_finite() {
        return Err(CoreError::numerical_breakdown(
            "initial leiden quality is not finite",
        ));
    }
    let mut passes = 0usize;
    let mut total_steps = 0usize;
    let mut outer_iter = 0usize;
    let mut converged = false;

    while total_steps < config.max_passes {
        let outer_start_quality = best_quality;
        let mut level = base_level.clone();
        let mut base_to_super: Vec<u32> = (0..n as u32).collect();
        let mut comm = best_labels.clone();
        let mut current_q = best_quality;
        let mut level_depth = 0usize;

        while total_steps < config.max_passes {
            let nl = level.num_nodes;
            if nl <= 1 {
                break;
            }

            total_steps += 1;
            let any_moved = move_nodes_fast(&level, &mut comm, gamma_eff, &mut rng);
            let mut num_outer = canonicalize_labels(&mut comm, nl);

            if any_moved {
                let next_q =
                    level.evaluate_quality(&comm, num_outer, config.objective, config.resolution);
                if !next_q.is_finite() {
                    return Err(CoreError::numerical_breakdown(
                        "leiden intermediate quality is not finite",
                    ));
                }
                if next_q - current_q > min_quality_gain_eff {
                    current_q = next_q;
                    passes += 1;
                    best_quality = next_q;
                    for i in 0..n {
                        best_labels[i] = comm[base_to_super[i] as usize];
                    }
                } else if level_depth > 0 || outer_iter == 0 {
                    break;
                } else if next_q > best_quality {
                    current_q = next_q;
                    best_quality = next_q;
                    for i in 0..n {
                        best_labels[i] = comm[base_to_super[i] as usize];
                    }
                } else {
                    comm.copy_from_slice(&best_labels);
                    num_outer = canonicalize_labels(&mut comm, nl);
                }
            } else if level_depth > 0 || outer_iter == 0 {
                break;
            }

            if num_outer == nl || total_steps >= config.max_passes {
                break;
            }

            let (refined_comm, num_refined) = refine_partition(
                &level,
                &comm,
                num_outer,
                gamma_eff,
                randomness_eff,
                &mut rng,
            );
            if num_refined == nl {
                break;
            }

            let mut lifted_comm = vec![0u32; num_refined];
            for u in 0..nl {
                lifted_comm[refined_comm[u] as usize] = comm[u];
            }
            for s in &mut base_to_super {
                *s = refined_comm[*s as usize];
            }

            level = level.aggregate(&refined_comm, num_refined);
            comm = lifted_comm;
            level_depth += 1;
        }

        if best_quality - outer_start_quality <= min_quality_gain_eff {
            converged = true;
            break;
        }
        outer_iter += 1;
    }

    let num_communities = split_disconnected_communities(graph, &mut best_labels);
    let (quality, modularity) = evaluate_base_partition(
        graph,
        &best_labels,
        num_communities,
        config.objective,
        config.resolution,
    );
    if !quality.is_finite() || !modularity.is_finite() {
        return Err(CoreError::numerical_breakdown(
            "leiden quality or modularity is not finite",
        ));
    }

    Ok(LeidenResult {
        labels: best_labels,
        num_communities,
        quality,
        modularity,
        passes,
        converged,
    })
}

#[cfg(test)]
mod tests_t63_leiden {
    use egraph_core::Graph;

    use crate::leiden::{LeidenConfig, LeidenObjective, leiden};

    #[test]
    fn leiden_modularity_and_cpm_are_scale_invariant_across_weight_multipliers() {
        // Weighted barbell + bridge + asymmetric weights (triggers non-trivial refinement choices).
        let mut edges = Vec::new();
        let mut base_w = Vec::new();
        for i in 0..5u32 {
            for j in (i + 1)..5 {
                edges.push((i, j));
                base_w.push(if i == 0 && j == 1 { 0.5 } else { 3.0 });
            }
        }
        for i in 5..10u32 {
            for j in (i + 1)..10 {
                edges.push((i, j));
                base_w.push(if i == 5 && j == 6 { 0.5 } else { 3.0 });
            }
        }
        edges.push((4, 5));
        base_w.push(0.4);
        edges.push((0, 9));
        base_w.push(0.2);

        let mut ref_labels = None;
        let mut ref_mod: Option<f64> = None;
        for alpha in [1e-4_f64, 1e-2, 1.0, 1e2] {
            let ws: Vec<f64> = base_w.iter().map(|&w| w * alpha).collect();
            let g = Graph::from_edges(10, &edges, Some(&ws), false, false).unwrap();
            let cfg = LeidenConfig::new()
                .with_objective(LeidenObjective::Modularity)
                .with_resolution(1.0)
                .with_randomness(0.5)
                .with_seed(17);
            let res = leiden(&g, &cfg).unwrap();
            if let (Some(rl), Some(rm)) = (ref_labels.as_ref(), ref_mod) {
                assert_eq!(
                    &res.labels, rl,
                    "Modularity labels drifted at alpha={alpha}"
                );
                assert!(
                    (res.modularity - rm).abs() < 1e-12,
                    "Modularity drifted at alpha={alpha}: {} vs {rm}",
                    res.modularity
                );
            } else {
                ref_labels = Some(res.labels);
                ref_mod = Some(res.modularity);
            }
        }

        // CPM with co-scaled resolution gamma -> alpha * gamma is also invariant.
        let mut ref_cpm_labels = None;
        for alpha in [1e-4_f64, 1e-2, 1.0, 1e2] {
            let ws: Vec<f64> = base_w.iter().map(|&w| w * alpha).collect();
            let g = Graph::from_edges(10, &edges, Some(&ws), false, false).unwrap();
            let cfg = LeidenConfig::new()
                .with_objective(LeidenObjective::Cpm)
                .with_resolution(0.6 * alpha)
                .with_randomness(0.5)
                .with_seed(17);
            let res = leiden(&g, &cfg).unwrap();
            if let Some(rl) = ref_cpm_labels.as_ref() {
                assert_eq!(&res.labels, rl, "CPM labels drifted at alpha={alpha}");
            } else {
                ref_cpm_labels = Some(res.labels);
            }
        }
    }

    #[test]
    fn leiden_modularity_vs_cpm_resolution_bisection_on_bridged_cliques() {
        // Two K_4 cliques bridged by 1 edge inside a larger ring of cliques (total m = 120):
        // Under Modularity(gamma=1): r(r-1)+1 = 13 < sqrt(2m) = 15.49 -> merges the pair of K_4s!
        // Under CPM(gamma=0.25): gamma = 0.25 > 1/r^2 = 1/16 -> strictly separates every K_4!
        let mut edges = Vec::new();
        // Pair of K_4s bridged by (3, 4) -> 13 edges
        for u in 0..4u32 {
            for v in (u + 1)..4 {
                edges.push((u, v));
            }
        }
        for u in 4..8u32 {
            for v in (u + 1)..8 {
                edges.push((u, v));
            }
        }
        edges.push((3, 4));
        // Add a K_15 clique (105 edges) + 1 weak bridge so total m = 119.
        for u in 8..23u32 {
            for v in (u + 1)..23 {
                edges.push((u, v));
            }
        }
        edges.push((7, 8));
        let g = Graph::<()>::from_unweighted_edges(23, &edges, false, false).unwrap();

        let mod_res = leiden(&g, &LeidenConfig::default()).unwrap();
        assert_eq!(mod_res.labels[0], mod_res.labels[4]);

        let cpm_res = leiden(
            &g,
            &LeidenConfig::new()
                .with_objective(LeidenObjective::Cpm)
                .with_resolution(0.25),
        )
        .unwrap();
        assert_ne!(cpm_res.labels[0], cpm_res.labels[4]);
    }
}
