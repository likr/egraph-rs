Community, Structural-Entropy & Backbone Solvers
================================================

Layout solvers designed to reveal community structure, untangle hairball graphs, pack groups into boxes, and refine cluster faithfulness.

Quadrilateral Simmelian Backbone
--------------------------------

.. autoclass:: egraph.BackboneSolver
   :members:
   :undoc-members:

.. autoclass:: egraph.BackboneResult
   :members:
   :undoc-members:

.. autoclass:: egraph.BackboneLayoutMode
   :members:
   :undoc-members:

.. autofunction:: egraph.extract_quadrilateral_backbone

Structural Entropy Layout (SEL)
-------------------------------

.. autoclass:: egraph.SelLayoutSolver
   :members:
   :undoc-members:

.. autoclass:: egraph.SelWeightMapping
   :members:
   :undoc-members:

.. autoclass:: egraph.SelLayoutBackend
   :members:
   :undoc-members:

Group-in-a-Box (GIB)
--------------------

.. autoclass:: egraph.GroupInABoxSolver
   :members:
   :undoc-members:

.. autoclass:: egraph.GibBox
   :members:
   :undoc-members:

.. autoclass:: egraph.GibBoxLayoutMode
   :members:
   :undoc-members:

.. autoclass:: egraph.GibIntraLayoutMode
   :members:
   :undoc-members:

Cluster-Faithful Refinement
---------------------------

.. autoclass:: egraph.ClusterRefineSolver
   :members:
   :undoc-members:

.. autoclass:: egraph.ClusterRefineMethod
   :members:
   :undoc-members:

.. autofunction:: egraph.refine_cluster_layout

Compound & Constrained Solvers (CoSE / fCoSE)
---------------------------------------------

.. autoclass:: egraph.CompoundHierarchy
   :members:
   :undoc-members:

.. autoclass:: egraph.CompoundRect
   :members:
   :undoc-members:

.. autofunction:: egraph.augment_graph_with_cluster_parents

.. autoclass:: egraph.CoseConfig
   :members:
   :undoc-members:

.. autoclass:: egraph.CoseSolver
   :members:
   :undoc-members:

.. autoclass:: egraph.CoseRepulsionBackend
   :members:
   :undoc-members:

.. autoclass:: egraph.FcoseConstraints
   :members:
   :undoc-members:

.. autoclass:: egraph.FcoseConfig
   :members:
   :undoc-members:

.. autoclass:: egraph.FcoseDraftGenerator
   :members:
   :undoc-members:

.. autoclass:: egraph.FcoseSolver
   :members:
   :undoc-members:

.. autoclass:: egraph.FcoseQuality
   :members:
   :undoc-members:
