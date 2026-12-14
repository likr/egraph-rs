MDS & Spectral Initializers
===========================

Published multidimensional scaling and spectral graph drawing initializers supporting ``TargetKind.Layout2d``, ``TargetKind.Layout3d``, and ``TargetKind.LayoutNd``.

LayoutGenerator Classes
-----------------------

.. autoclass:: egraph.ClassicalMds
   :members:
   :undoc-members:

.. autoclass:: egraph.PivotMds
   :members:
   :undoc-members:

.. autoclass:: egraph.Hde
   :members:
   :undoc-members:

.. autoclass:: egraph.RdMds
   :members:
   :undoc-members:

.. autoclass:: egraph.KorenSpectral
   :members:
   :undoc-members:

.. autoclass:: egraph.SpectralFilter
   :members:
   :undoc-members:

.. autoclass:: egraph.SpectralCoordsConfig
   :members:
   :undoc-members:

.. autoclass:: egraph.SpectralCoordsReport
   :members:
   :undoc-members:

.. autoclass:: egraph.SpectralCoords
   :members:
   :undoc-members:

Functional Wrappers & Normalization Helpers
-------------------------------------------

.. autofunction:: egraph.classical_mds
.. autofunction:: egraph.classical_mds_2d
.. autofunction:: egraph.classical_mds_from_distances
.. autofunction:: egraph.pivot_mds
.. autofunction:: egraph.pivot_mds_init
.. autofunction:: egraph.pivot_mds_from_distances
.. autofunction:: egraph.select_maxmin_sp_pivots
.. autofunction:: egraph.representative_mds
.. autofunction:: egraph.hde
.. autofunction:: egraph.hde_nd
.. autofunction:: egraph.rd_mds
.. autofunction:: egraph.koren_spectral_init
.. autofunction:: egraph.normalize_layout_2d
.. autofunction:: egraph.robust_normalize_layout_2d
.. autofunction:: egraph.per_axis_robust_normalize_layout_2d
