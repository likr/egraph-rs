tsNET Neighborhood Layouts (``TsNetSolver``)
============================================

This example demonstrates the published :class:`egraph.TsNetSolver` constructors and typed :class:`egraph.TsNetBackend` selectors:

* ``TsNetSolver.from_graph_partial_bfs`` for direct partial-BFS :math:`k`-NN construction (Meidiana et al., 2025)
* ``TsNetSolver.from_knn`` paired with :func:`egraph.partial_bfs_knn`
* ``TsNetSolver.from_probabilities_with_stages`` paired with :func:`egraph.compute_knn_probabilities` and custom :class:`egraph.TsNetStage` schedules

Partial-BFS ``from_graph_partial_bfs`` and ``TsNetBackend.Exact``
-----------------------------------------------------------------

.. testcode:: python

    import egraph as eg

    graph = eg.load_dataset("lesmis")
    layout = eg.pivot_mds_init(graph, num_pivots=16, seed=42)

    solver = eg.TsNetSolver.from_graph_partial_bfs(
        graph,
        k=15,
        uniform_perplexity=15.0,
        backend=eg.TsNetBackend.Exact,
        stage_iterations=(25, 25, 40),
        seed=42,
    )
    solver.run(layout)

    assert layout.is_all_finite()
    assert solver.resolved_backend == eg.TsNetBackend.Exact
    report = eg.evaluate_metrics(
        graph,
        layout,
        [
            eg.MetricTarget.ScaleNormalizedStress,
            eg.MetricTarget.NeighborhoodPreservation1Hop,
            eg.MetricTarget.NeighborhoodPreservation2Hop,
            eg.MetricTarget.CrossingNumber,
        ],
    )
    assert 0.0 <= report["neighborhood_preservation_2hop"] <= 1.0
    print("tsNET partial-BFS status:", solver.status)

.. testoutput:: python

    tsNET partial-BFS status: SolverStatus.Completed

Custom :math:`k`-NN (``from_knn``) and Stage Schedules (``from_probabilities_with_stages``)
-------------------------------------------------------------------------------------------

.. testcode:: python

    import egraph as eg

    graph = eg.load_dataset("lesmis")
    knn = eg.partial_bfs_knn(graph, k=15, seed=42)

    # FIt-SNE FFT repulsion from precomputed k-NN distances
    layout_knn = eg.pivot_mds_init(graph, num_pivots=16, seed=42)
    eg.TsNetSolver.from_knn(
        knn,
        uniform_perplexity=15.0,
        backend=eg.TsNetBackend.FitFft,
        stage_iterations=(25, 25, 40),
        seed=42,
    ).run(layout_knn)
    assert layout_knn.is_all_finite()

    # Precomputed conditional-entropy probabilities + custom TsNetStage list + Barnes–Hut
    probs = eg.compute_knn_probabilities(knn, 15.0)
    stages = [
        eg.TsNetStage(20, exaggeration=4.0, lambda_kl=1.0, lambda_c=0.1, lambda_r=0.0),
        eg.TsNetStage(20, exaggeration=1.5, lambda_kl=1.0, lambda_c=0.01, lambda_r=0.0),
        eg.TsNetStage(30, exaggeration=1.0, lambda_kl=1.0, lambda_c=0.0, lambda_r=0.01),
    ]
    layout_stages = eg.pivot_mds_init(graph, num_pivots=16, seed=42)
    solver_bh = eg.TsNetSolver.from_probabilities_with_stages(
        probs,
        stages,
        backend=eg.TsNetBackend.BarnesHut,
        seed=42,
    )
    solver_bh.run(layout_stages)
    assert layout_stages.is_all_finite()
    assert solver_bh.resolved_backend == eg.TsNetBackend.BarnesHut
    print("Resolved custom-stage backend:", solver_bh.resolved_backend)

.. testoutput:: python

    Resolved custom-stage backend: TsNetBackend.BarnesHut
