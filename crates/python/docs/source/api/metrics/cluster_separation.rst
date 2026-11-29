Cluster Separation & Validity Metrics
=====================================

Class consistency, density measures, SepMe visual separation measures, internal/external cluster validity indices, and spatial cluster area/patch coherence metrics.

Result Classes
--------------

.. autoclass:: egraph.PartitionAgreement
   :members:
   :undoc-members:

.. autoclass:: egraph.ClusterAreaReport
   :members:
   :undoc-members:

.. autoclass:: egraph.AdjustedPatchNigDetail
   :members:
   :undoc-members:

Class Consistency & Density Measures
------------------------------------

.. autofunction:: egraph.distance_consistency
.. autofunction:: egraph.distribution_consistency
.. autofunction:: egraph.class_density_measure
.. autofunction:: egraph.histogram_density_measure
.. autofunction:: egraph.neighborhood_hit

SepMe Visual Separation
-----------------------

.. autofunction:: egraph.sepme_knng
.. autofunction:: egraph.sepme_rng
.. autofunction:: egraph.sepme_gab
.. autofunction:: egraph.sepme_gong

Cluster Validity & Partition Agreement
--------------------------------------

.. autofunction:: egraph.silhouette_score
.. autofunction:: egraph.calinski_harabasz_score
.. autofunction:: egraph.davies_bouldin_score
.. autofunction:: egraph.partition_agreement
.. autofunction:: egraph.cq_kmeans
.. autofunction:: egraph.cq_hac
.. autofunction:: egraph.pairwise_distance_overlap_error

Spatial Area & Patch Coherence
------------------------------

.. autofunction:: egraph.cluster_area_faithfulness
.. autofunction:: egraph.cluster_area_faithfulness_detail
.. autofunction:: egraph.adjusted_patch_nig
.. autofunction:: egraph.adjusted_patch_nig_detail
.. autofunction:: egraph.adjusted_patch_nig_multiscale
