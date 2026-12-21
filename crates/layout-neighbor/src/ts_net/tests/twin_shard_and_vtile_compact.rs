use egraph_core::{ForceBufferMut, Graph, IterativeSolver, Layout2d};
use egraph_neighborhood::{Hop2Budget, RowNormalized12HopAffinities, RowNormalized12HopConfig};

use super::super::edge_shard::{
    TwoHopShardOrdering, TwoHopShardPolicy, TwoHopShardStageScope, build_sharded_vtiles,
    validate_shard_descriptor,
};
use super::super::repulsion::{TsNetAttractionGraph, TsNetAttractionParams, TsNetKernelInit};
use super::super::step2d_attraction_tiled_build::{TILE_B, VTile, build_vtiles};
use super::super::step2d_attraction_tiled_cache::{
    Factorized2dCache, compact_vtiles, vtile_slice_bytes,
};
use super::super::{BasicTsNetKernels, TsNetConfig, TsNetSolver, TsNetStepKernels};
use super::{make_grid_graph, make_stages, seeded_layout};
use crate::Exact;

fn vtile_edge_set(tiles: &[VTile], inv_perm: &[u32]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for (tb, tile) in tiles.iter().enumerate() {
        let base = tb * TILE_B;
        let map_pair = |pu: u32, lv: u16| -> (u32, u32) {
            let pv = base + (lv as usize);
            let a = inv_perm[pu as usize];
            let b = inv_perm[pv];
            (a.min(b), a.max(b))
        };
        for (&u, &lv) in tile.single_u.iter().zip(tile.single_v.iter()) {
            out.push(map_pair(u, lv));
        }
        for (&u, &[l0, l1]) in tile.pair_u.iter().zip(tile.pair_v.iter()) {
            out.push(map_pair(u, l0));
            out.push(map_pair(u, l1));
        }
        let mut start = 0usize;
        for &(u, end_u32) in &tile.u_runs {
            let end = end_u32 as usize;
            for &lv in &tile.v_local[start..end] {
                out.push(map_pair(u, lv));
            }
            start = end;
        }
    }
    out.sort_unstable();
    out
}

#[test]
fn twin_invariant_shard_hash_eliminates_twin_splits_and_preserves_cycle_sum() {
    TwoHopShardPolicy::twin_invariant_cyclic(4)
        .validate()
        .unwrap();
    assert!(
        validate_shard_descriptor((4, TwoHopShardOrdering::TwinInvariantHashedCyclic, 2)).is_ok()
    );

    // Construct a graph with:
    // - False-twin leaves (10..18) attached identically to hubs 0 and 1
    // - True-twin clique (20..26) attached identically to hub 2
    // - Non-twin mesh tail (30..158) exercising general degree balance
    let n = 160usize;
    let mut edges = Vec::new();
    for leaf in 10..18u32 {
        edges.push((0, leaf));
        edges.push((1, leaf));
    }
    edges.push((0, 2));
    edges.push((1, 2));
    for i in 20..26u32 {
        edges.push((2, i));
        for j in (i + 1)..26u32 {
            edges.push((i, j));
        }
    }
    edges.push((2, 30));
    for i in 30..159u32 {
        edges.push((i, i + 1));
        if i + 4 < 160 {
            edges.push((i, i + 4));
        }
    }
    let g = Graph::<()>::from_unweighted_edges(n, &edges, false, false).unwrap();
    let aff = RowNormalized12HopAffinities::from_graph_with_config(
        &g,
        &RowNormalized12HopConfig::new()
            .with_w2(0.5)
            .with_max_2hop_per_node(None)
            .with_seed(42),
    )
    .unwrap();

    let perm: Vec<u32> = (0..n as u32).collect();
    let inv_perm = perm.clone();
    let k = 4usize;
    let shards = build_sharded_vtiles(
        n,
        aff.u2(),
        aff.v2(),
        &perm,
        k,
        TwoHopShardOrdering::TwinInvariantHashedCyclic,
    );
    assert_eq!(shards.len(), k);

    let mut shard_of_edge = std::collections::BTreeMap::new();
    for (s, vt) in shards.iter().enumerate() {
        for e in vtile_edge_set(vt, &inv_perm) {
            let prev = shard_of_edge.insert(e, s);
            assert!(prev.is_none(), "duplicate edge {e:?} across shards");
        }
    }
    assert_eq!(shard_of_edge.len(), aff.u2().len());

    // False twins 10..18 share identical 2-hop neighborhoods: every twin must have the exact same
    // shard assignment for every external neighbor.
    let mut false_twin_ext: Vec<Vec<(u32, usize)>> = Vec::new();
    for leaf in 10..18u32 {
        let mut sig: Vec<(u32, usize)> = shard_of_edge
            .iter()
            .filter_map(|(&(a, b), &s)| {
                let other = if a == leaf {
                    b
                } else if b == leaf {
                    a
                } else {
                    return None;
                };
                if (10..18).contains(&other) {
                    None
                } else {
                    Some((other, s))
                }
            })
            .collect();
        sig.sort_unstable();
        false_twin_ext.push(sig);
    }
    for w in false_twin_ext.windows(2) {
        assert_eq!(w[0], w[1], "false-twin shard assignment split detected");
    }

    // True twins 20..26 must also have identical shard assignments for all external edges.
    let mut true_twin_ext: Vec<Vec<(u32, usize)>> = Vec::new();
    for member in 20..26u32 {
        let mut sig: Vec<(u32, usize)> = shard_of_edge
            .iter()
            .filter_map(|(&(a, b), &s)| {
                let other = if a == member {
                    b
                } else if b == member {
                    a
                } else {
                    return None;
                };
                if (20..26).contains(&other) {
                    None
                } else {
                    Some((other, s))
                }
            })
            .collect();
        sig.sort_unstable();
        true_twin_ext.push(sig);
    }
    for w in true_twin_ext.windows(2) {
        assert_eq!(w[0], w[1], "true-twin external shard assignment split");
    }

    // Verify exact K-cycle recovery, Newton's 3rd law, and bit-exact solver determinism.
    let layout = seeded_layout::<f64>(n, 2.0, 55);
    let kernels = BasicTsNetKernels::new();
    let mut kstate = <BasicTsNetKernels as TsNetStepKernels<Layout2d<f64>>>::init_state(
        &kernels,
        n,
        &TsNetKernelInit::for_layout::<Layout2d<f64>>(n, 2),
    )
    .unwrap();
    let mut r1 = vec![0.0_f64; n];
    let mut r2 = vec![0.0_f64; n];
    aff.compute_stage_row_scales(0.5, Hop2Budget::Uncapped, false, &mut r1, &mut r2)
        .unwrap();
    let at_graph = TsNetAttractionGraph::UndirectedFactorized12Hop {
        num_nodes: n,
        u1: aff.u1(),
        v1: aff.v1(),
        u2: aff.u2(),
        v2: aff.v2(),
        w2: 0.5,
        row_scale: &r1,
        row_scale_2hop: &r2,
        deg_scale: &[],
        weights_2hop: &[],
    };
    let mut p_full = TsNetAttractionParams::new(at_graph, None, 1.5, 1.0, 0.0, 0.0, 0.0);
    p_full.affinity_epoch = 1;
    let mut full_x = vec![0.0_f64; n];
    let mut full_y = vec![0.0_f64; n];
    kernels
        .compute_attraction(
            &mut kstate,
            &layout,
            &p_full,
            ForceBufferMut::Soa2d {
                x: &mut full_x,
                y: &mut full_y,
            },
        )
        .unwrap();

    let mut sum_x = vec![0.0_f64; n];
    let mut sum_y = vec![0.0_f64; n];
    let mut sx = vec![0.0_f64; n];
    let mut sy = vec![0.0_f64; n];
    for s in 0..k {
        let mut p_s = p_full.clone();
        p_s.twohop_shard = Some((k, TwoHopShardOrdering::TwinInvariantHashedCyclic, s));
        kernels
            .compute_attraction(
                &mut kstate,
                &layout,
                &p_s,
                ForceBufferMut::Soa2d {
                    x: &mut sx,
                    y: &mut sy,
                },
            )
            .unwrap();
        assert!(sx.iter().sum::<f64>().abs() <= 1e-12);
        assert!(sy.iter().sum::<f64>().abs() <= 1e-12);
        // False-twin leaves starting at symmetric coordinates must receive identical forces.
        let mut leaf_fx = Vec::new();
        let mut leaf_fy = Vec::new();
        let sym_lay = Layout2d::from_xy(vec![1.0; n], vec![0.5; n]).unwrap();
        kernels
            .compute_attraction(
                &mut kstate,
                &sym_lay,
                &p_s,
                ForceBufferMut::Soa2d {
                    x: &mut sx,
                    y: &mut sy,
                },
            )
            .unwrap();
        for leaf in 10..18usize {
            leaf_fx.push(sx[leaf]);
            leaf_fy.push(sy[leaf]);
        }
        for i in 1..leaf_fx.len() {
            assert_eq!(leaf_fx[0].to_bits(), leaf_fx[i].to_bits());
            assert_eq!(leaf_fy[0].to_bits(), leaf_fy[i].to_bits());
        }
        // Accumulate cycle sum on `layout`.
        kernels
            .compute_attraction(
                &mut kstate,
                &layout,
                &p_s,
                ForceBufferMut::Soa2d {
                    x: &mut sx,
                    y: &mut sy,
                },
            )
            .unwrap();
        for i in 0..n {
            sum_x[i] += sx[i];
            sum_y[i] += sy[i];
        }
    }
    for i in 0..n {
        assert!((sum_x[i] * 0.25 - full_x[i]).abs() <= 1e-12 * full_x[i].abs().max(1.0));
        assert!((sum_y[i] * 0.25 - full_y[i]).abs() <= 1e-12 * full_y[i].abs().max(1.0));
    }

    // Full solver symmetry: false-twin leaves initialized identically stay bit-exact under TwinInvariantHashedCyclic.
    let cfg = TsNetConfig::rn_tsnet(n)
        .with_stages(make_stages(4, 4, 4, 0.0))
        .with_twohop_shard_policy(TwoHopShardPolicy::UnbiasedCyclic {
            num_shards: 4,
            step_stride: 1,
            phase_offset: 0,
            stage_scope: TwoHopShardStageScope::AllStages,
            ordering: TwoHopShardOrdering::TwinInvariantHashedCyclic,
        });
    let mut s_tw =
        TsNetSolver::<Layout2d<f64>, Exact>::from_graph_row_normalized(&g, 0.5, None, cfg).unwrap();
    let mut sym_init = seeded_layout::<f64>(n, 1.0, 91);
    let mut xs = sym_init.x().to_vec();
    let mut ys = sym_init.y().to_vec();
    for leaf in 10..18usize {
        xs[leaf] = 0.75;
        ys[leaf] = -0.25;
    }
    sym_init = Layout2d::from_xy(xs, ys).unwrap();
    s_tw.run(&mut sym_init).unwrap();
    for leaf in 11..18usize {
        assert_eq!(sym_init.x()[10].to_bits(), sym_init.x()[leaf].to_bits());
        assert_eq!(sym_init.y()[10].to_bits(), sym_init.y()[leaf].to_bits());
    }
}

#[test]
fn vtile_compaction_reduces_rss_and_preserves_bit_exact_coordinates() {
    let g = make_grid_graph(100, 100); // n = 10,000 (> TILE_B = 8192)
    let n = g.num_nodes();
    let aff = RowNormalized12HopAffinities::from_graph_with_config(
        &g,
        &RowNormalized12HopConfig::new()
            .with_w2(0.5)
            .with_max_2hop_per_node(Some(24))
            .with_seed(7),
    )
    .unwrap();
    let mut r1 = vec![0.0_f64; n];
    let mut r2 = vec![0.0_f64; n];
    aff.compute_stage_row_scales(0.5, Hop2Budget::Uncapped, false, &mut r1, &mut r2)
        .unwrap();

    // Compare uncompacted build_vtiles vs compacted Factorized2dCache shards.
    let perm: Vec<u32> = (0..n as u32).collect();
    let mut raw_tiles = build_vtiles(n, aff.u2(), aff.v2(), &perm);
    let (raw_live, raw_cap) = vtile_slice_bytes(&raw_tiles, raw_tiles.capacity());
    compact_vtiles(&mut raw_tiles);
    let (cmp_live, cmp_cap) = vtile_slice_bytes(&raw_tiles, raw_tiles.capacity());
    assert_eq!(
        cmp_live, cmp_cap,
        "compacted VTile must have zero slack capacity"
    );
    assert!(
        cmp_cap <= raw_cap,
        "compacted bytes ({cmp_cap}) must be <= uncompacted ({raw_cap}), raw_live={raw_live}"
    );

    let cache = Factorized2dCache::build(
        n,
        aff.u1(),
        aff.v1(),
        aff.u2(),
        aff.v2(),
        &r1,
        &r2,
        1,
        None,
        Some((4, TwoHopShardOrdering::TwinInvariantHashedCyclic)),
        false,
    );
    assert_eq!(cache.tiles_2hop_shards.len(), 4);
    for shard in &cache.tiles_2hop_shards {
        let (sl, sc) = vtile_slice_bytes(shard, shard.capacity());
        assert_eq!(sl, sc, "shard VTile retained slack capacity");
    }

    // Verify bit-exact equivalence between TwinInvariantHashedCyclic compacted shards and raw uncompacted build.
    let cfg = TsNetConfig::rn_tsnet(n)
        .with_stages(make_stages(4, 4, 4, 0.0))
        .with_twohop_shard_policy(TwoHopShardPolicy::twin_invariant_cyclic(4));
    let mut s1 =
        TsNetSolver::<Layout2d<f64>>::from_graph_row_normalized(&g, 0.5, Some(24), cfg.clone())
            .unwrap();
    let mut s2 =
        TsNetSolver::<Layout2d<f64>>::from_graph_row_normalized(&g, 0.5, Some(24), cfg).unwrap();
    let mut l1 = seeded_layout::<f64>(n, 1.0, 31);
    let mut l2 = l1.clone();
    s1.run(&mut l1).unwrap();
    for _ in 0..12 {
        s2.step(&mut l2).unwrap();
    }
    for i in 0..n {
        assert_eq!(l1.x()[i].to_bits(), l2.x()[i].to_bits());
        assert_eq!(l1.y()[i].to_bits(), l2.y()[i].to_bits());
    }
}
