Community Detection & Graph Coarsening
======================================

Single-threaded community detection algorithms returning typed zero-copy result objects, alongside graph coarsening.

Result & Objective Classes
--------------------------

.. autoclass:: egraph.LouvainResult
   :members:
   :undoc-members:

.. autoclass:: egraph.LeidenResult
   :members:
   :undoc-members:

.. autoclass:: egraph.LeidenObjective
   :members:
   :undoc-members:

.. autoclass:: egraph.KMeansResult
   :members:
   :undoc-members:

.. autoclass:: egraph.LabelPropagationResult
   :members:
   :undoc-members:

.. autoclass:: egraph.SpectralClusteringResult
   :members:
   :undoc-members:

Community Detection & Coarsening Functions
------------------------------------------

.. autofunction:: egraph.louvain_communities
.. autofunction:: egraph.leiden_communities
.. autofunction:: egraph.spectral_clustering
.. autofunction:: egraph.label_propagation
.. autofunction:: egraph.kmeans_plus_plus
.. autofunction:: egraph.coarsen_graph
