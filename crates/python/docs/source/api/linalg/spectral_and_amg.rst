Spectral Diffusion, AMG-PCG & Effective Resistance
==================================================

Symmetric eigensolvers, Chebyshev heat-kernel SpMV, diffusion and resistance embeddings, Aggregation-Based Algebraic Multigrid PCG, effective resistances, and resistance curvature flow.

Eigensolvers, Diffusion & Chebyshev Heat Kernel
-----------------------------------------------

.. autofunction:: egraph.symmetric_eigen_jacobi
.. autofunction:: egraph.smallest_laplacian_eigenpairs
.. autofunction:: egraph.chebyshev_heat_spmv
.. autofunction:: egraph.chebyshev_heat_spmv_matrix
.. autofunction:: egraph.compute_diffusion_embedding
.. autofunction:: egraph.compute_resistance_embedding

AMG-PCG Linear Solver
---------------------

.. autoclass:: egraph.AmgPcgSolver
   :members:
   :undoc-members:

.. autoclass:: egraph.AmgLaplacianKind
   :members:
   :undoc-members:

.. autoclass:: egraph.AmgSolveResult
   :members:
   :undoc-members:

.. autoclass:: egraph.AmgBatchSolveResult
   :members:
   :undoc-members:

Effective Resistance & Resistance Curvature Flow
------------------------------------------------

.. autoclass:: egraph.EffectiveResistanceResult
   :members:
   :undoc-members:

.. autoclass:: egraph.ResistanceCurvatureFlowResult
   :members:
   :undoc-members:

.. autoclass:: egraph.SuggestedGeometry
   :members:
   :undoc-members:

.. autofunction:: egraph.compute_effective_resistances
.. autofunction:: egraph.resistance_curvature_flow
