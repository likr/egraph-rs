Unified Force & Neighborhood Models (t-FDP, ibUMAP, GUMAP, SNAP-tFDP, FA2, Yifan Hu)
========================================================================================

This example demonstrates the published force-directed and neighborhood-preserving solvers in v6, all sharing the cooperative ``step()`` / ``run_steps()`` / ``run()`` interface over ``CsrGraph`` and ``Layout2d``.

``TFdpSolver``, ``IbUmapSolver``, ``GuMapSolver``, and ``SnapTFdpSolver``
-------------------------------------------------------------------------

.. testcode:: python

    import egraph as eg

    edges = [(i, (i + 1) % 12) for i in range(12)] + [(0, 6), (3, 9)]
    graph = eg.CsrGraph.from_edges(12, edges)

    # Bounded Student-t FDP (Zhong et al., 2024; ibFFT backend)
    l_tfdp = eg.pivot_mds_init(graph, num_pivots=6, seed=42)
    eg.TFdpSolver(
        graph, alpha=0.1, backend=eg.FieldRepulsionBackend.IbFft, iterations=30, seed=42
    ).run(l_tfdp)
    assert l_tfdp.is_all_finite()

    # Partial-BFS k-NN & fuzzy simplicial set for ibUMAP and GUMAP
    knn = eg.partial_bfs_knn(graph, k=6, seed=42)
    fuzzy = eg.compute_fuzzy_simplicial_set(knn)

    # Interpolation-Based UMAP (ibUMAP via fuzzy simplicial set)
    l_ibumap = eg.pivot_mds_init(graph, num_pivots=6, seed=42)
    eg.IbUmapSolver.from_fuzzy_set(
        fuzzy, backend=eg.FieldRepulsionBackend.IbFft, iterations=30, seed=42
    ).run(l_ibumap)
    assert l_ibumap.is_all_finite()

    # Partial-BFS GUMAP
    l_gumap = eg.pivot_mds_init(graph, num_pivots=6, seed=42)
    eg.GuMapSolver.from_knn(knn, iterations=30, seed=42).run(l_gumap)
    assert l_gumap.is_all_finite()

    # SNAP-tFDP (edge-incident negative sampling, float32)
    l_snap = eg.pivot_mds_init(graph, num_pivots=6, seed=42, dtype=eg.Dtype.Float32)
    eg.SnapTFdpSolver(graph, iterations=30, seed=42, dtype=eg.Dtype.Float32).run(l_snap)
    assert l_snap.dtype == eg.Dtype.Float32 and l_snap.is_all_finite()

    print("t-FDP, ibUMAP, GUMAP, and SNAP-tFDP complete")

.. testoutput:: python

    t-FDP, ibUMAP, GUMAP, and SNAP-tFDP complete

``ForceAtlas2Solver`` and ``YifanHuSolver``
-------------------------------------------

.. testcode:: python

    import egraph as eg

    edges = [(i, (i + 1) % 12) for i in range(12)] + [(0, 6), (3, 9)]
    graph = eg.CsrGraph.from_edges(12, edges)

    # ForceAtlas2 (Barnes–Hut)
    l_fa2 = eg.pivot_mds_init(graph, num_pivots=6, seed=42)
    eg.ForceAtlas2Solver(
        graph, backend=eg.ForceBackend.BarnesHut, iterations=30, seed=42
    ).run(l_fa2)
    assert l_fa2.is_all_finite()

    # Multilevel Yifan Hu (EC+MIVS coarsening)
    l_hu = eg.pivot_mds_init(graph, num_pivots=6, seed=42)
    eg.YifanHuSolver(
        graph, backend=eg.ForceBackend.Auto, max_iterations_per_level=20, seed=42
    ).run(l_hu)
    assert l_hu.is_all_finite()

    print("ForceAtlas2 and Yifan Hu complete")

.. testoutput:: python

    ForceAtlas2 and Yifan Hu complete
