Selective Evaluation (``evaluate_metrics``)
===========================================

Compute only the quality metrics you need in a single pass via :func:`egraph.evaluate_metrics`, :class:`egraph.MetricTarget`, and :class:`egraph.MetricReport` (including degree-aware ``dGG``/``dRNG`` and degree-constrained ``dcGG``/``dcRNG`` proximity targets configured via ``proximity_num_sectors``).

Use ``num_samples`` (default ``4096``) to control the crossing-sampling budget and ``np_num_samples`` (default ``None``, falling back to ``num_samples``) to override the sampled neighborhood-preservation budget independently. Passing ``original_layout`` is supported only for 2D Euclidean layouts (:class:`egraph.Layout2d`); supplying ``original_layout`` with :class:`egraph.Layout3d`, :class:`egraph.LayoutNd`, or :class:`egraph.ManifoldLayout2d` raises :class:`egraph.UnsupportedOperationError`.

Dispatcher, Targets & Report
----------------------------

.. autoclass:: egraph.MetricTarget
   :members:
   :undoc-members:

.. autoclass:: egraph.MetricReport
   :members:
   :undoc-members:

.. autofunction:: egraph.evaluate_metrics
