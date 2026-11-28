Non-Euclidean Manifold Layouts (``ManifoldLayout2d``)
=====================================================

This example demonstrates non-Euclidean layouts on the Poincaré hyperbolic disk (``ManifoldKind.HyperbolicPoincare``), Lorentz hyperboloid (``ManifoldKind.HyperbolicLorentz``), spherical surface (``ManifoldKind.Spherical``), and 2D periodic torus (``ManifoldKind.Torus2d``) using :class:`egraph.ManifoldLayout2d`, polymorphic ``run(manifold)`` solvers with ``target=eg.TargetKind.Manifold2d``, physical geodesic rescaling (``rescale_geodesic``, ``scale``, ``aspect``, ``metric()``), torus auto-panning, and geodesic metrics/crossings.

Hyperbolic, Lorentz, Spherical & Torus Optimization
---------------------------------------------------

.. testcode:: python

    import egraph as eg

    graph = eg.CsrGraph.from_edges(
        8,
        [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 6), (3, 7)],
    )

    for kind in (
        eg.ManifoldKind.HyperbolicPoincare,
        eg.ManifoldKind.HyperbolicLorentz,
        eg.ManifoldKind.Spherical,
        eg.ManifoldKind.Torus2d,
    ):
        manifold = eg.ManifoldLayout2d.init(kind, graph.num_nodes, seed=42)
        sgd = eg.SgdSolver.full(
            graph, target=eg.TargetKind.Manifold2d, iterations=30, seed=42
        )
        sgd.run(manifold)
        coords = manifold.coords()
        d01 = manifold.geodesic_distance(0, 1)
        assert coords.shape == (8, 2) and d01 >= 0.0
        print(f"{kind}: shape={coords.shape}")

.. testoutput:: python

    ManifoldKind.HyperbolicPoincare: shape=(8, 2)
    ManifoldKind.HyperbolicLorentz: shape=(8, 2)
    ManifoldKind.Spherical: shape=(8, 2)
    ManifoldKind.Torus2d: shape=(8, 2)

Lorentz-to-Poincaré Conversion, Geodesic Rescaling, Torus Auto-Pan & Crossings
------------------------------------------------------------------------------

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

    # Torus optimization and optimal boundary auto-pan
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
    print("Manifold geodesics and crossings complete")

.. testoutput:: python

    Manifold geodesics and crossings complete
