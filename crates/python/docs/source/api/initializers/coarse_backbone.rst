Coarse Louvain Backbone & Clustered Projection
==============================================

Multi-level Louvain coarsening, area-reserved coarse backbone initialization (``generate()``), and rigid cluster-level projection helpers.

Coarse Backbone Generator & Results
-----------------------------------

.. autoclass:: egraph.CoarseBackbone
   :members:
   :undoc-members:

.. autoclass:: egraph.CoarseBackboneResult
   :members:
   :undoc-members:

.. autoclass:: egraph.CoarseBackboneStats
   :members:
   :undoc-members:

.. autoclass:: egraph.LouvainCoarsenResult
   :members:
   :undoc-members:

.. autoclass:: egraph.CoarseDistanceBackend
   :members:
   :undoc-members:

.. autoclass:: egraph.CoarseEdgeLengthMode
   :members:
   :undoc-members:

Functional Helpers & Clustered Projection
-----------------------------------------

.. autofunction:: egraph.coarse_backbone_init
.. autofunction:: egraph.louvain_coarsen
.. autofunction:: egraph.project_clustered_layout
.. autofunction:: egraph.project_clustered_layout_with_radii
.. autofunction:: egraph.align_clustered_centroids
.. autofunction:: egraph.project_clustered_rectangle_no_overlap_2d
