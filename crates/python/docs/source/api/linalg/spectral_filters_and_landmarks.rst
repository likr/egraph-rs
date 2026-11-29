Spectral Filters & Geodesic Landmarks
=====================================

Regularized Chebyshev Difference-of-Gaussians spectral filters, anisotropic Laplacians, DoG Varadhan landmarks, and pivoted regularized harmonic-geodesic (rHGH) landmarks.

Regularized Chebyshev DoG & Spectral Filters
--------------------------------------------

.. autoclass:: egraph.ChebyshevDogKernel
   :members:
   :undoc-members:

.. autoclass:: egraph.SpectralMomentStats
   :members:
   :undoc-members:

.. autoclass:: egraph.SpectralFilterProjection
   :members:
   :undoc-members:

.. autofunction:: egraph.anisotropic_laplacian
.. autofunction:: egraph.build_dog_terms
.. autofunction:: egraph.build_regularized_dog_terms
.. autofunction:: egraph.adaptive_chebyshev_degree
.. autofunction:: egraph.adaptive_chebyshev_degree_scaled
.. autofunction:: egraph.compute_chebyshev_bandpass_coefficients
.. autofunction:: egraph.project_psd_spectral_filter
.. autofunction:: egraph.chebyshev_dog_jl_embedding
.. autofunction:: egraph.chebyshev_dog_jl_embedding_matrix
.. autofunction:: egraph.spectral_moment_stats

DoG Varadhan & Pivoted rHGH Landmarks
-------------------------------------

.. autoclass:: egraph.DogVaradhanLandmarks
   :members:
   :undoc-members:

.. autoclass:: egraph.DogVaradhanStats
   :members:
   :undoc-members:

.. autoclass:: egraph.RhghLandmarks
   :members:
   :undoc-members:

.. autoclass:: egraph.RhghLandmarkStats
   :members:
   :undoc-members:

.. autoclass:: egraph.RhghLandmarksResult
   :members:
   :undoc-members:

.. autofunction:: egraph.compute_regularized_dog_varadhan_landmarks
.. autofunction:: egraph.compute_regularized_dog_varadhan_landmarks_from_matrix
.. autofunction:: egraph.compute_pivoted_rhgh_landmarks
.. autofunction:: egraph.compute_horvitz_thompson_gamma
.. autofunction:: egraph.apply_relative_distance_floor
