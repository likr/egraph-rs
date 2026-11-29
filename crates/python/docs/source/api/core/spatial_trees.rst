Spatial Trees & Geometry Utilities
==================================

Spatial indexing structures for 3D Barnes–Hut force approximation, :math:`N`-dimensional dynamic nearest-neighbor queries, Delaunay triangulation, and axis-aligned rectangle overlap detection.

Spatial Index Classes
---------------------

.. autoclass:: egraph.ArenaOctree3d
   :members:
   :undoc-members:

.. autoclass:: egraph.DynamicKdTree
   :members:
   :undoc-members:

Triangulation & Overlap Detection
---------------------------------

.. autofunction:: egraph.delaunay_triangulation
.. autofunction:: egraph.delaunay_to_csr
.. autofunction:: egraph.rectangle_overlaps
