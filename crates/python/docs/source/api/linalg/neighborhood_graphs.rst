Neighborhood Graphs & Affinity Builders
=======================================

Partial-BFS, 1+2-hop CSR, and adaptive :math:`k`-NN construction, conditional-entropy t-SNE probabilities, row-normalized graph affinities, and UMAP fuzzy simplicial sets.

Neighborhood & Probability Containers
-------------------------------------

.. autoclass:: egraph.KnnGraph
   :members:
   :undoc-members:

.. autoclass:: egraph.KnnStats
   :members:
   :undoc-members:

.. autoclass:: egraph.KnnBuildResult
   :members:
   :undoc-members:

.. autoclass:: egraph.SparseProbabilities
   :members:
   :undoc-members:

.. autoclass:: egraph.Sparse12HopPairs
   :members:
   :undoc-members:

Builders
--------

.. autofunction:: egraph.partial_bfs_knn
.. autofunction:: egraph.compute_knn_probabilities
.. autofunction:: egraph.graph_row_normalized_probabilities
.. autofunction:: egraph.symmetrize_row_normalized
.. autofunction:: egraph.compute_fuzzy_simplicial_set
.. autofunction:: egraph.find_ab_params

1+2-Hop CSR & Adaptive Neighborhood Builders
--------------------------------------------

.. autofunction:: egraph.extract_1hop_2hop_csr
.. autofunction:: egraph.extract_sparse_1hop_2hop_pairs
.. autofunction:: egraph.build_pure_2hop_knn
.. autofunction:: egraph.build_capped_12hop_knn
.. autofunction:: egraph.build_hybrid_adaptive_knn
.. autofunction:: egraph.build_rerank_knn
.. autofunction:: egraph.build_gumap_12hop_priority_csr
.. autofunction:: egraph.compute_2hop_neighborhood_sizes
.. autofunction:: egraph.compute_nodewise_2hop_perplexities
.. autofunction:: egraph.compute_median_2hop_perplexity
.. autofunction:: egraph.graph_12hop_row_normalized_probabilities
.. autofunction:: egraph.build_row_normalized_12hop_probabilities
