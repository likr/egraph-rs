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
