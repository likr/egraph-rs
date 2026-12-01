Quality Evaluation and Visualization
====================================

This chapter covers selective metric evaluation via :func:`egraph.evaluate_metrics` and :class:`egraph.MetricTarget`, standalone stress, neighborhood, crossing, overlap, and cluster-validity metrics, and plotting with ``matplotlib``.

Selective Evaluation (``evaluate_metrics`` + ``MetricTarget``)
--------------------------------------------------------------

Use :func:`egraph.evaluate_metrics` with a list of :class:`egraph.MetricTarget` enum members to compute only the metrics you need in a single pass, returning a :class:`egraph.MetricReport`:

.. testcode:: python

    import egraph as eg

    sbm, labels = eg.generate_sbm_graph([10, 10, 10], p_intra=0.5, p_inter=0.03, seed=42)
    layout = eg.pivot_mds_init(sbm, num_pivots=12, seed=42)
    eg.StressMajorizationSolver.from_graph(sbm, max_iterations=40).run(layout)

    report = eg.evaluate_metrics(
        sbm,
        layout,
        [
            eg.MetricTarget.ScaleNormalizedStress,
            eg.MetricTarget.NeighborhoodPreservation1Hop,
            eg.MetricTarget.NeighborhoodPreservation2Hop,
            eg.MetricTarget.Crosslessness,
            eg.MetricTarget.DistanceConsistency,
            eg.MetricTarget.SilhouetteScore,
            eg.MetricTarget.CqKmeansAri,
            eg.MetricTarget.CqHacHom,
        ],
        labels=labels,
        seed=42,
    )
    print("Evaluated metrics:", sorted(report.keys()))

.. testoutput:: python

    Evaluated metrics: ['cq_hac_hom', 'cq_kmeans_ari', 'crosslessness', 'distance_consistency', 'neighborhood_preservation_1hop', 'neighborhood_preservation_2hop', 'scale_normalized_stress', 'silhouette_score']

Standalone Stress, Proximity, Crossing, Overlap, and Cluster Metrics
--------------------------------------------------------------------

All published metrics can also be called directly for fine-grained inspection:

* **Stress & Neighborhoods**: :func:`egraph.scale_normalized_stress`, :func:`egraph.neighborhood_preservation_1hop`, :func:`egraph.neighborhood_preservation_2hop`, and Eades et al. (2017) unweighted shape-based proximity preservation :func:`egraph.relative_neighborhood_preservation` (:math:`S_{\mathrm{RNG}}`) and :func:`egraph.gabriel_graph_preservation` (:math:`S_{\mathrm{GG}}`).
* **Crossings & Overlap Removal**: :func:`egraph.crosslessness`, :func:`egraph.sweep_crossing_number`, :func:`egraph.prism_distortion`, :func:`egraph.nor_metrics`, :func:`egraph.sprawlter_nn`.
* **Cluster Separation & Agreement**: :func:`egraph.distance_consistency`, :func:`egraph.silhouette_score`, :func:`egraph.partition_agreement`, :func:`egraph.cq_kmeans`, :func:`egraph.cq_hac`.

.. testcode:: python

    import numpy as np
    import egraph as eg

    sbm, labels = eg.generate_sbm_graph([10, 10, 10], p_intra=0.5, p_inter=0.03, seed=42)
    layout = eg.pivot_mds_init(sbm, num_pivots=12, seed=42)
    eg.StressMajorizationSolver.from_graph(sbm, max_iterations=40).run(layout)

    sns = eg.scale_normalized_stress(sbm, layout)
    np1 = eg.neighborhood_preservation_1hop(sbm, layout)
    np2 = eg.neighborhood_preservation_2hop(sbm, layout)
    srng = eg.relative_neighborhood_preservation(sbm, layout)
    sgg = eg.gabriel_graph_preservation(sbm, layout)
    cl = eg.crosslessness(sbm, layout)
    scn = eg.sweep_crossing_number(sbm, layout)

    # Overlap-removal distortion, NOR, and Sprawlter-NN
    adjusted = layout.copy()
    hw = np.full(sbm.num_nodes, 0.05, dtype=np.float64)
    hh = np.full(sbm.num_nodes, 0.05, dtype=np.float64)
    eg.PrismOverlapRemoval(hw, hh, seed=42).run(adjusted)
    sigma_dist, sigma_disp = eg.prism_distortion(layout, adjusted)
    nor = eg.nor_metrics(layout, adjusted, hw, hh, graph=sbm)
    spw = eg.sprawlter_nn(adjusted, hw, hh)

    # Cluster validity & partition agreement
    dsc = eg.distance_consistency(layout, labels)
    sil = eg.silhouette_score(layout, labels)
    leiden = eg.leiden_communities(sbm, seed=42)
    pa = eg.partition_agreement(labels, leiden.labels)
    ck = eg.cq_kmeans(layout, labels, seed=42)
    ch = eg.cq_hac(layout, labels)

    assert sns >= 0.0 and 0.0 <= np1 <= 1.0 and 0.0 <= np2 <= 1.0
    assert 0.0 <= srng <= 1.0 and 0.0 <= sgg <= 1.0 and 0.0 <= cl <= 1.0 and scn >= 0.0
    assert sigma_dist >= 0.0 and sigma_disp >= 0.0 and nor.oo_nni >= 0.0 and spw >= 0.0
    assert 0.0 <= dsc <= 1.0 and -1.0 <= sil <= 1.0 and pa.ari <= 1.0
    assert ck.ari <= 1.0 and ch.homogeneity <= 1.0
    print("Standalone quality metrics complete")

.. testoutput:: python

    Standalone quality metrics complete

Visualization with ``to_networkx`` and ``matplotlib``
-----------------------------------------------------

Use :func:`egraph.interop.to_networkx` with ``layout=`` to attach node coordinates as ``pos`` attributes and draw directly with NetworkX and ``matplotlib``:

.. testcode:: python

    import networkx as nx
    import matplotlib.pyplot as plt
    import egraph as eg
    from egraph.interop import to_networkx

    sbm, labels = eg.generate_sbm_graph([10, 10, 10], p_intra=0.5, p_inter=0.03, seed=42)
    layout = eg.pivot_mds_init(sbm, num_pivots=12, seed=42)
    eg.StressMajorizationSolver.from_graph(sbm, max_iterations=40).run(layout)

    nx_graph = to_networkx(sbm, layout=layout)
    pos = {n: data["pos"] for n, data in nx_graph.nodes(data=True)}

    fig, ax = plt.subplots(figsize=(6, 5))
    nx.draw(nx_graph, pos, ax=ax, node_color=labels, cmap=plt.cm.Set2, node_size=120, edge_color="gray", alpha=0.8)
    plt.close(fig)
    print("Visualization created for", nx_graph.number_of_nodes(), "nodes")

.. testoutput:: python

    Visualization created for 30 nodes

Next Steps
----------

* :doc:`../examples/index` - Explore standalone examples and interactive Colab notebooks
* :doc:`../reference/paper_mapping` - Review literature citations for all algorithms and metrics
* :doc:`../api/metrics/index` - Full quality metrics API reference
