3D and Non-Euclidean Manifold Layouts
======================================

This chapter covers 3D and :math:`N`-dimensional Euclidean coordinate buffers as well as non-Euclidean Riemannian manifold layouts on hyperbolic, spherical, and periodic torus surfaces.

Euclidean 3D (``Layout3d`` + ``ArenaOctree3d``) and :math:`N`-D (``LayoutNd``)
------------------------------------------------------------------------------

Pass explicit ``target=eg.TargetKind.Layout3d`` or ``target=eg.TargetKind.LayoutNd`` when constructing multi-space solvers:

* :class:`egraph.Layout3d`: Zero-copy ``(N, 3)`` SoA coordinate buffer paired with :class:`egraph.ArenaOctree3d` for 3D Barnes–Hut repulsion.
* :class:`egraph.LayoutNd`: Arbitrary-dimensional ``(N, dims)`` buffer (inspect ``layout.dims``).

.. testcode:: python

    import egraph as eg

    karate = eg.load_dataset("karate")

    # 3D Barnes–Hut ForceAtlas2 layout + direct ArenaOctree3d query
    layout_3d = eg.Layout3d.init(karate.num_nodes, seed=42)
    eg.ForceAtlas2Solver(
        karate,
        target=eg.TargetKind.Layout3d,
        backend=eg.ForceBackend.BarnesHut,
        iterations=30,
        seed=42,
    ).run(layout_3d)

    octree = eg.ArenaOctree3d()
    octree.build(layout_3d.coords(copy=False))
    repulsion = octree.compute_coulomb_repulsion(theta=0.5)
    assert layout_3d.coords(copy=False).shape == (34, 3) and repulsion.shape == (34, 3)

    # 4D SGD layout
    layout_4d = eg.LayoutNd.init(karate.num_nodes, dims=4, seed=42)
    eg.SgdSolver.full(
        karate, target=eg.TargetKind.LayoutNd, iterations=30, seed=42
    ).run(layout_4d)
    assert layout_4d.dims == 4 and layout_4d.coords(copy=False).shape == (34, 4)
    print("3D and 4D layouts complete")

.. testoutput:: python

    3D and 4D layouts complete

Non-Euclidean Manifolds (``ManifoldLayout2d`` + ``ManifoldKind``)
------------------------------------------------------------------

:class:`egraph.ManifoldLayout2d` supports four Riemannian geometries selected via :class:`egraph.ManifoldKind`:

* ``ManifoldKind.HyperbolicPoincare``: Poincaré hyperbolic disk (:math:`\|x\| < 1`) (Nickel & Kiela, 2017).
* ``ManifoldKind.HyperbolicLorentz``: Lorentz hyperboloid with ``to_poincare_layout()`` projection (Nickel & Kiela, 2018).
* ``ManifoldKind.Spherical``: Unit sphere :math:`S^2` in ``(longitude, colatitude)`` coordinates (Kobourov & Wampler, 2005).
* ``ManifoldKind.Torus2d``: Flat periodic 2D torus :math:`[0, 1)^2` with ``torus_auto_pan(graph)`` (Chen et al., 2020).

Pass ``target=eg.TargetKind.Manifold2d`` to manifold-capable solvers (``SgdSolver``, ``StressMajorizationSolver``, ``KamadaKawaiSolver``, ``FruchtermanReingoldSolver``, ``TsNetSolver``, ``GuMapSolver``), and evaluate geometry-aware quality with :func:`egraph.geodesic_distortion` and manifold crossing counters:

.. testcode:: python

    import egraph as eg

    # Hyperbolic tree on Lorentz hyperboloid -> Poincaré disk + geodesic rescaling
    tree = eg.generate_hyperbolic_tree(branching_factor=2, depth=3)
    lorentz = eg.ManifoldLayout2d.init(
        eg.ManifoldKind.HyperbolicLorentz, tree.num_nodes, seed=42
    )
    eg.SgdSolver.full(
        tree, target=eg.TargetKind.Manifold2d, iterations=40, seed=42
    ).run(lorentz)

    poincare = lorentz.to_poincare_layout()
    poincare.rescale_geodesic(1.5)
    assert poincare.kind == eg.ManifoldKind.HyperbolicPoincare and poincare.scale == 1.5
    gd = eg.geodesic_distortion(tree, poincare)
    hyp_crossings = eg.hyperbolic_crossing_number(tree, poincare)
    assert gd >= 0.0 and hyp_crossings >= 0

    # Spherical geodesic layout & spherical crossings
    ico = eg.generate_spherical_icosphere(subdivisions=1)
    sphere = eg.ManifoldLayout2d.init(
        eg.ManifoldKind.Spherical, ico.num_nodes, seed=42
    )
    eg.StressMajorizationSolver(
        ico, target=eg.TargetKind.Manifold2d, max_iterations=25
    ).run(sphere)
    sph_crossings = eg.spherical_crossing_number(ico, sphere)
    assert sph_crossings >= 0

    # Torus layout & optimal boundary auto-pan
    torus_graph = eg.generate_torus_grid(4, 4)
    torus = eg.ManifoldLayout2d.init(
        eg.ManifoldKind.Torus2d, torus_graph.num_nodes, seed=42
    )
    eg.SgdSolver.full(
        torus_graph, target=eg.TargetKind.Manifold2d, iterations=30, seed=42
    ).run(torus)
    panned = torus.torus_auto_pan(torus_graph)
    tor_crossings = eg.torus_crossing_number(torus_graph, panned)
    assert panned.coords().shape == (16, 2) and tor_crossings >= 0
    print("Manifold layouts complete")

.. testoutput:: python

    Manifold layouts complete

Next Steps
----------

* :doc:`06_postprocessing_overlap_and_bundling` - Remove node overlaps and bundle edges
* :doc:`../examples/manifold_layouts` - Additional manifold operations and crossing inspections
