Multilevel, Community, and Constrained / DAG Layouts
=====================================================

This chapter covers community detection, graph coarsening, backbone and cluster-aware layouts, treemaps, and directed acyclic graph (DAG) layered constraints.

Community Detection & Graph Coarsening
--------------------------------------

``egraph`` provides five zero-copy community/clustering routines returning typed Result objects with a ``uint32`` ``.labels`` array:

* :func:`egraph.louvain_communities`: Louvain modularity optimization (Blondel et al., 2008).
* :func:`egraph.leiden_communities`: Leiden clustering with :class:`egraph.LeidenObjective` (``Modularity`` or ``Cpm``) (Traag et al., 2019).
* :func:`egraph.spectral_clustering`: Normalized spectral clustering (Ng et al., 2001).
* :func:`egraph.label_propagation`: Near-linear-time label propagation (Raghavan et al., 2007).
* :func:`egraph.kmeans_plus_plus`: :math:`k`-means++ clustering on coordinate matrices (Arthur & Vassilvitskii, 2007).
* :func:`egraph.coarsen_graph`: Contracts a graph according to community labels (Walshaw, 2003).

.. testcode:: python

    import egraph as eg

    sbm, true_labels = eg.generate_sbm_graph([12, 12, 12], p_intra=0.45, p_inter=0.03, seed=42)

    louvain = eg.louvain_communities(sbm, seed=42)
    leiden = eg.leiden_communities(sbm, objective=eg.LeidenObjective.Modularity, seed=42)
    spec = eg.spectral_clustering(sbm, k=3, seed=42)
    lp = eg.label_propagation(sbm, seed=42)

    layout = eg.pivot_mds_init(sbm, num_pivots=12, seed=42)
    km = eg.kmeans_plus_plus(layout.coords(copy=False), k=3, seed=42)

    coarse_g, node_to_coarse, coarse_sizes, num_c = eg.coarsen_graph(sbm, leiden.labels)
    assert len(leiden.labels) == sbm.num_nodes
    assert coarse_g.num_nodes == num_c and len(node_to_coarse) == sbm.num_nodes
    print("Leiden communities:", leiden.num_communities, "Coarse nodes:", coarse_g.num_nodes)

.. testoutput:: python

    Leiden communities: 3 Coarse nodes: 3

Backbone, Structural Entropy, Group-in-a-Box, and Cluster Refinement
--------------------------------------------------------------------

Use these published solvers to reveal community structure and hairball backbones:

* :class:`egraph.BackboneSolver`: Quadrilateral Simmelian backbone layout with :class:`egraph.BackboneLayoutMode` (``StressMajorization``, ``Sgd``) (Nocaj et al., 2015).
* :class:`egraph.SelLayoutSolver`: Structural Entropy Layout with :class:`egraph.SelWeightMapping` and :class:`egraph.SelLayoutBackend` (Xue et al., 2025).
* :class:`egraph.GroupInABoxSolver`: Partitions the canvas into cluster boxes using :class:`egraph.GibBoxLayoutMode` (``SquarifiedTreemap``, Rodrigues et al., 2011; ``ForceDirected``, Chaturvedi et al., 2014) and :class:`egraph.GibIntraLayoutMode` (``Fr``, ``SgdFull``, ``YifanHu``).
* :class:`egraph.ClusterRefineSolver`: Post-layout cluster tightening using :class:`egraph.ClusterRefineMethod` (``Kmeans``, ``Hac``) (Cai et al., 2024).
* :func:`egraph.squarified_treemap`: Standalone squarified treemap rectangle packing (Bruls et al., 2000).

.. testcode:: python

    import egraph as eg

    sbm, labels = eg.generate_sbm_graph([12, 12, 12], p_intra=0.45, p_inter=0.03, seed=42)

    l_bb = eg.pivot_mds_init(sbm, num_pivots=12, seed=42)
    eg.BackboneSolver(
        sbm, layout_mode=eg.BackboneLayoutMode.StressMajorization, iterations=40, seed=42
    ).run(l_bb)

    l_sel = eg.pivot_mds_init(sbm, num_pivots=12, seed=42)
    eg.SelLayoutSolver(
        sbm,
        mapping=eg.SelWeightMapping.Sigmoid,
        layout_backend=eg.SelLayoutBackend.Fr,
        iterations=40,
        seed=42,
    ).run(l_sel)

    l_gib = eg.Layout2d.zeros(sbm.num_nodes)
    gib = eg.GroupInABoxSolver(
        sbm,
        labels,
        box_mode=eg.GibBoxLayoutMode.SquarifiedTreemap,
        intra_mode=eg.GibIntraLayoutMode.Fr,
        intra_iterations=30,
        seed=42,
    )
    gib.run(l_gib)

    l_cr = eg.pivot_mds_init(sbm, num_pivots=12, seed=42)
    eg.ClusterRefineSolver.from_graph(
        sbm, labels, method=eg.ClusterRefineMethod.Kmeans, max_iterations=5, seed=42
    ).run(l_cr)

    rects = eg.squarified_treemap([10.0, 20.0, 30.0], width=100.0, height=60.0)
    assert len(gib.boxes()) == 3 and rects.shape == (3, 4)
    print("Clustered layouts complete, GIB boxes:", len(gib.boxes()))

.. testoutput:: python

    Clustered layouts complete, GIB boxes: 3

DAG Layering, Transitive Reduction, and Separation Constraints
--------------------------------------------------------------

For directed graphs, combine cycle removal, transitive reduction, layer assignment (:class:`egraph.LayeringMethod`), and 1D VPSC projection (:class:`egraph.SeparationConstraint` + :func:`egraph.project_layout_axis` with :class:`egraph.LayoutAxis`):

.. testcode:: python

    import egraph as eg

    dag_raw = eg.generate_layered_dag(4, 4, edge_prob=0.5, seed=42)
    dag = eg.remove_cycles(dag_raw)
    dag_tr = eg.transitive_reduction(dag)

    layers = eg.assign_layers(dag_tr, method=eg.LayeringMethod.NetworkSimplex)
    constraints = eg.generate_layered_constraints(dag_tr, layers, min_layer_distance=2.0)

    layout = eg.Layout2d.init(dag_tr.num_nodes, seed=42)
    eg.StressMajorizationSolver.from_graph(dag_tr, max_iterations=30).run(layout)

    # Enforce vertical layer separation along Y and custom horizontal ordering along X
    eg.project_layout_axis(layout, eg.LayoutAxis.Y, constraints)
    eg.project_layout_axis(layout, eg.LayoutAxis.X, [eg.SeparationConstraint(0, 1, 1.5)])

    assert layout.x(1) - layout.x(0) >= 1.5 - 1e-6
    print("DAG layers:", int(layers.max()) + 1, "constraints:", len(constraints))

.. testoutput:: python

    DAG layers: 4 constraints: 24

Next Steps
----------

* :doc:`05_3d_and_manifold_layouts` - Explore 3D, :math:`N`-D, and non-Euclidean manifolds
* :doc:`06_postprocessing_overlap_and_bundling` - Apply overlap removal and edge bundling
* :doc:`07_quality_evaluation_and_visualization` - Evaluate cluster quality and render plots
