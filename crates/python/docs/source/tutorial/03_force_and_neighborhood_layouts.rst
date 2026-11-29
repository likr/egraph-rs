Force-Directed and Neighborhood-Preserving Layouts
==================================================

This chapter covers classical and multilevel force-directed solvers alongside modern neighborhood-preserving embedding algorithms.

Force-Directed and Multilevel Solvers
-------------------------------------

``egraph`` provides six published force-directed solvers with typed backend enums:

* :class:`egraph.ForceAtlas2Solver`: Continuous force-directed layout with ``backend=eg.ForceBackend.Auto | Exact | BarnesHut`` (Jacomy et al., 2014).
* :class:`egraph.YifanHuSolver`: Multilevel coarsening + Barnes–Hut force layout (``backend=eg.ForceBackend``) (Hu, 2005).
* :class:`egraph.LinLogSolver`: :math:`(a, r)`-PolyLog energy model with :class:`egraph.LinLogRepulsion` (``EdgeRepulsion``, ``NodeRepulsion``) (Noack, 2007).
* :class:`egraph.FruchtermanReingoldSolver`: Classic spring-embedder supporting :class:`egraph.FrBackend` (``Auto``, ``Exact``, ``BarnesHut``, ``Grid``) (Fruchterman & Reingold, 1991).
* :class:`egraph.GemSolver`: Adaptive local-temperature force layout (``Layout2d``) (Frick et al., 1995).
* :class:`egraph.GripSolver`: Multilevel filtration placement (``Layout2d``) (Gajer & Kobourov, 2002).

.. testcode:: python

    import egraph as eg

    karate = eg.load_dataset("karate")
    lesmis = eg.load_dataset("lesmis")

    l_fa2 = eg.pivot_mds_init(karate, num_pivots=16, seed=42)
    eg.ForceAtlas2Solver(
        karate, backend=eg.ForceBackend.BarnesHut, iterations=30, seed=42
    ).run(l_fa2)

    l_yh = eg.pivot_mds_init(lesmis, num_pivots=16, seed=42)
    eg.YifanHuSolver(
        lesmis, backend=eg.ForceBackend.Auto, max_iterations_per_level=20, seed=42
    ).run(l_yh)

    l_ll = eg.pivot_mds_init(karate, num_pivots=16, seed=42)
    eg.LinLogSolver(
        karate,
        backend=eg.ForceBackend.BarnesHut,
        repulsion_model=eg.LinLogRepulsion.EdgeRepulsion,
        iterations=30,
        seed=42,
    ).run(l_ll)

    l_fr = eg.pivot_mds_init(karate, num_pivots=16, seed=42)
    eg.FruchtermanReingoldSolver(
        karate, backend=eg.FrBackend.Grid, iterations=30, seed=42
    ).run(l_fr)

    l_gem = eg.pivot_mds_init(karate, num_pivots=16, seed=42)
    eg.GemSolver(karate, max_iterations=50, seed=42).run(l_gem)

    l_grip = eg.Layout2d.init(karate.num_nodes, seed=42)
    eg.GripSolver(karate, rounds_min=5, rounds_max=15, seed=42).run(l_grip)

    assert all(l.is_all_finite() for l in (l_fa2, l_yh, l_ll, l_fr, l_gem, l_grip))
    print("Force-directed solvers complete")

.. testoutput:: python

    Force-directed solvers complete

tsNET Neighborhood Layouts (``TsNetSolver``)
--------------------------------------------

:class:`egraph.TsNetSolver` preserves local graph neighborhoods via Kullback–Leibler divergence minimization across :class:`egraph.TsNetBackend` (``Auto``, ``Auto2d``, ``Auto3d``, ``FitFft``, ``LinearFft``, ``BarnesHut``, ``Exact``):

* ``TsNetSolver.from_graph_partial_bfs(graph, k=..., uniform_perplexity=..., backend=...)``: Builds partial-BFS :math:`k`-NN distances directly from a graph (Meidiana et al., 2025).
* ``TsNetSolver.from_knn(knn, ...)``: Uses a precomputed :class:`egraph.KnnGraph` (e.g., from :func:`egraph.partial_bfs_knn`).
* ``TsNetSolver.from_probabilities(probs, ...)``: Uses precomputed :class:`egraph.SparseProbabilities` (e.g., from :func:`egraph.compute_knn_probabilities`).

.. testcode:: python

    import egraph as eg

    lesmis = eg.load_dataset("lesmis")
    knn = eg.partial_bfs_knn(lesmis, k=15, seed=42)
    probs = eg.compute_knn_probabilities(knn, 15.0)

    l_bfs = eg.pivot_mds_init(lesmis, num_pivots=16, seed=42)
    eg.TsNetSolver.from_graph_partial_bfs(
        lesmis,
        k=15,
        uniform_perplexity=15.0,
        backend=eg.TsNetBackend.Auto,
        stage_iterations=(20, 20, 30),
        seed=42,
    ).run(l_bfs)

    l_knn = eg.pivot_mds_init(lesmis, num_pivots=16, seed=42)
    eg.TsNetSolver.from_knn(
        knn,
        uniform_perplexity=15.0,
        backend=eg.TsNetBackend.FitFft,
        stage_iterations=(20, 20, 30),
        seed=42,
    ).run(l_knn)

    l_prob = eg.pivot_mds_init(lesmis, num_pivots=16, seed=42)
    eg.TsNetSolver.from_probabilities(
        probs,
        backend=eg.TsNetBackend.Auto,
        stage_iterations=(20, 20, 30),
        seed=42,
    ).run(l_prob)

    assert l_bfs.is_all_finite() and l_knn.is_all_finite() and l_prob.is_all_finite()
    print("tsNET layouts complete")

.. testoutput:: python

    tsNET layouts complete

t-FDP, ibUMAP, GUMAP, and Sampling-Based Neighbor Embeddings
------------------------------------------------------------

For fast neighborhood-preserving layouts on medium to large graphs, use:

* :class:`egraph.TFdpSolver`: Bounded Student-:math:`t` repulsion paired with linear and short-range Student-:math:`t` attraction, supporting ``backend=eg.FieldRepulsionBackend.Auto | IbFft | BarnesHut | Exact`` (Zhong et al., 2024).
* :class:`egraph.IbUmapSolver`: Interpolation-based UMAP constructed via ``from_knn(knn, ...)`` or ``from_fuzzy_set(probs, ...)`` using :func:`egraph.compute_fuzzy_simplicial_set` (Chen et al., 2026).
* :class:`egraph.GuMapSolver`: Partial-BFS UMAP constructed via ``from_knn(knn, ...)`` or ``from_fuzzy_set(probs, ...)`` (Meidiana & Hong, 2025).
* :class:`egraph.SnapTFdpSolver`: Sparse negative-sampling Student-:math:`t` layout (Chen et al., 2026).
* :class:`egraph.LargeVisSolver` (Tang et al., 2016), :class:`egraph.DrGraphSolver` (Zhu et al., 2021), and :class:`egraph.GraphCneSolver` with :class:`egraph.GraphCneObjective` (``InfoNce``: Böhm et al., 2025; ``NegTSne``: Böhm et al., 2022).

.. testcode:: python

    import egraph as eg

    lesmis = eg.load_dataset("lesmis")
    knn = eg.partial_bfs_knn(lesmis, k=15, seed=42)
    fuzzy = eg.compute_fuzzy_simplicial_set(knn)

    solvers = [
        eg.TFdpSolver(lesmis, alpha=0.1, backend=eg.FieldRepulsionBackend.IbFft, iterations=30, seed=42),
        eg.IbUmapSolver.from_knn(knn, backend=eg.FieldRepulsionBackend.IbFft, iterations=30, seed=42),
        eg.IbUmapSolver.from_fuzzy_set(fuzzy, backend=eg.FieldRepulsionBackend.IbFft, iterations=30, seed=42),
        eg.GuMapSolver.from_knn(knn, iterations=30, seed=42),
        eg.GuMapSolver.from_fuzzy_set(fuzzy, iterations=30, seed=42),
        eg.SnapTFdpSolver(lesmis, iterations=30, seed=42),
        eg.LargeVisSolver(lesmis, iterations=30, seed=42),
        eg.DrGraphSolver(lesmis, iterations=40, seed=42),
        eg.GraphCneSolver(lesmis, objective=eg.GraphCneObjective.InfoNce, iterations=40, seed=42),
    ]

    for solver in solvers:
        layout = eg.pivot_mds_init(lesmis, num_pivots=16, seed=42)
        solver.run(layout)
        assert layout.is_all_finite()

    print("Ran embedding solvers:", len(solvers))

.. testoutput:: python

    Ran embedding solvers: 9

Next Steps
----------

* :doc:`04_multilevel_community_and_constrained_layouts` - Cluster graphs, extract backbones, and enforce DAG constraints
* :doc:`../examples/tsnet_layouts` - Explore multi-stage ``TsNetStage`` pipelines
* :doc:`../examples/unified_force_models` - Compare t-FDP, ibUMAP, GUMAP, and SNAP-tFDP
