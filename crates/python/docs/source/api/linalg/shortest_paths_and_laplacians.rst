Shortest Paths & Graph Laplacians
=================================

Reusable shortest-path workspaces (BFS and Dijkstra) and sparse CSR Laplacian matrix builders.

Sparse Matrix & Shortest-Path Workspaces
----------------------------------------

.. autoclass:: egraph.CsrMatrix
   :members:
   :undoc-members:

.. autoclass:: egraph.DijkstraWorkspace
   :members:
   :undoc-members:

.. autofunction:: egraph.dijkstra_single_source
.. autofunction:: egraph.all_pairs_dijkstra
.. autofunction:: egraph.bfs_single_source
.. autofunction:: egraph.all_pairs_bfs

Graph Laplacian Builders
------------------------

.. autoclass:: egraph.LaplacianKind
   :members:
   :undoc-members:

.. autofunction:: egraph.laplacian
.. autofunction:: egraph.combinatorial_laplacian
.. autofunction:: egraph.symmetric_normalized_laplacian
.. autofunction:: egraph.random_walk_laplacian
.. autofunction:: egraph.shifted_normalized_laplacian
