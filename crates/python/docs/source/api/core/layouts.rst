Coordinate Buffers & Manifolds
==============================

Structure-of-Arrays (SoA) coordinate containers for 2D, 3D, :math:`N`-dimensional Euclidean spaces, non-Euclidean Riemannian manifolds, and edge routing polylines.

Euclidean Layouts
-----------------

.. autoclass:: egraph.Layout2d
   :members:
   :undoc-members:

.. autoclass:: egraph.Layout3d
   :members:
   :undoc-members:

.. autoclass:: egraph.LayoutNd
   :members:
   :undoc-members:

Non-Euclidean Manifolds
-----------------------

.. autoclass:: egraph.ManifoldLayout2d
   :members:
   :undoc-members:

Manifold Geodesic & Coordinate Helpers
--------------------------------------

Standalone Poincaré disk, Lorentz hyperboloid, spherical, and periodic torus geometric helpers.

.. autofunction:: egraph.poincare_distance
.. autofunction:: egraph.poincare_mobius_add
.. autofunction:: egraph.poincare_einstein_midpoint
.. autofunction:: egraph.lorentz_distance
.. autofunction:: egraph.lorentz_exp_map
.. autofunction:: egraph.lorentz_log_map
.. autofunction:: egraph.lorentz_einstein_midpoint
.. autofunction:: egraph.lorentz_to_poincare_point
.. autofunction:: egraph.spherical_distance
.. autofunction:: egraph.torus_distance
.. autofunction:: egraph.wrap_torus_point
.. autofunction:: egraph.torus_edge_segments
.. autofunction:: egraph.torus_layout_edge_segments

Edge Polylines
--------------

.. autoclass:: egraph.EdgePolylines
   :members:
   :undoc-members:
