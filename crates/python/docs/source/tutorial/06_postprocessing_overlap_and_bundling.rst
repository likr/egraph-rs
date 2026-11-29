Post-Processing: Overlap Removal and Edge Bundling
====================================================

This chapter covers post-layout overlap removal for node labels/bounding boxes and Force-Directed Edge Bundling (FDEB).

Node Overlap Removal
--------------------

``egraph`` implements four published overlap removal methods plus exact VPSC rectangle projection:

* :class:`egraph.PrismOverlapRemoval`: :math:`O(N \log N)` Delaunay proximity-stress solver (Gansner & Hu, 2010).
* :class:`egraph.GTreeOverlapRemoval`: Proximity-MST overlap removal (Nachmanson et al., 2016).
* :class:`egraph.ForbidOverlapRemoval`: Fast Overlap Removal By SGD with :class:`egraph.ForbidVariant` (``SparseForbid``, ``Forbid``, ``ForbidPrime``) (Giovannangeli et al., 2023).
* :class:`egraph.PfsPrimeOverlapRemoval`: Scan-line PFS' ``LayoutTransform`` using ``.apply(layout)`` (Hayashi et al., 1998).
* :func:`egraph.project_rectangle_no_overlap_2d`: 2D VPSC rectangle overlap projection (Dwyer et al., 2006).

.. testcode:: python

    import numpy as np
    import egraph as eg

    coords = np.array(
        [[0.0, 0.0], [0.05, 0.02], [0.02, 0.06], [0.08, 0.04], [0.1, 0.01], [0.04, 0.09]],
        dtype=np.float64,
    )
    original = eg.Layout2d.from_coords(coords)
    radii = np.full(6, 0.2, dtype=np.float64)
    half_widths = np.full(6, 0.2, dtype=np.float64)
    half_heights = np.full(6, 0.15, dtype=np.float64)

    # PRISM (circular radii)
    l_prism = original.copy()
    prism = eg.PrismOverlapRemoval.from_radii(radii, max_iterations=50, padding=0.05, seed=42)
    prism.run(l_prism)
    assert prism.last_overlap_count == 0

    # GTree (rectangular boxes)
    l_gtree = original.copy()
    gtree = eg.GTreeOverlapRemoval(half_widths, half_heights, max_iterations=20, padding=0.02, seed=42)
    gtree.run(l_gtree)
    assert gtree.last_overlap_count == 0

    # FORBID (SparseForbid variant)
    l_forbid = original.copy()
    forbid = eg.ForbidOverlapRemoval(
        half_widths, half_heights, variant=eg.ForbidVariant.SparseForbid, padding=0.02, seed=42
    )
    forbid.run(l_forbid)
    assert forbid.last_overlap_count == 0

    # PFS' (LayoutTransform.apply)
    l_pfs = original.copy()
    pfs = eg.PfsPrimeOverlapRemoval(half_widths, half_heights, padding=0.02, seed=42)
    pfs.apply(l_pfs)
    assert pfs.last_overlap_count == 0

    # 2D VPSC projection
    l_vpsc = original.copy()
    eg.project_rectangle_no_overlap_2d(l_vpsc, half_widths, half_heights)
    assert len(eg.rectangle_overlaps(l_vpsc, half_widths, half_heights)) == 0
    print("All overlap removal passes produced zero overlaps")

.. testoutput:: python

    All overlap removal passes produced zero overlaps

Force-Directed Edge Bundling (``EdgePolylines`` + ``FdebSolver``)
-----------------------------------------------------------------

:class:`egraph.FdebSolver` operates on :class:`egraph.EdgePolylines` control points constructed from a ``CsrGraph`` and layout:

.. testcode:: python

    import egraph as eg

    edges = [(0, 4), (0, 5), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)]
    graph = eg.CsrGraph.from_edges(6, edges)
    layout = eg.Layout2d.from_coords(
        [
            [-1.0, -1.5],
            [-1.0, -0.5],
            [-1.0, 0.5],
            [-1.0, 1.5],
            [1.0, -0.5],
            [1.0, 0.5],
        ]
    )

    polylines = eg.EdgePolylines.straight_line_from_graph(graph, layout)
    fdeb = eg.FdebSolver(polylines, cycles=3, steps_per_cycle=15)
    fdeb.run(polylines)

    offsets = polylines.edge_offsets()
    points = polylines.points()
    assert len(offsets) == fdeb.num_edges + 1 and points.shape[1] == 2
    print("Bundled edges:", fdeb.num_edges, "total polyline points:", polylines.total_points)

.. testoutput:: python

    Bundled edges: 8 total polyline points: 72

Next Steps
----------

* :doc:`07_quality_evaluation_and_visualization` - Quantify overlap distortion via ``prism_distortion``, ``nor_metrics``, and ``sprawlter_nn``
* :doc:`../examples/prism_overlap_removal` - Detailed PRISM example
* :doc:`../examples/fdeb` - Detailed FDEB example
