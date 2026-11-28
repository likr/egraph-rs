TFdpSolver
==========

Cooperative bounded Student-$t$ force-directed placement (``t-FDP``) solver supporting ``target=TargetKind.Layout2d | TargetKind.Layout3d | TargetKind.LayoutNd`` with ``backend=FieldRepulsionBackend.IbFft | FieldRepulsionBackend.BarnesHut | FieldRepulsionBackend.Exact`` (``FieldRepulsionBackend.Auto`` resolves to ``FieldRepulsionBackend.IbFft`` on ``TargetKind.Layout2d``, ``FieldRepulsionBackend.BarnesHut`` on ``TargetKind.Layout3d``, and ``FieldRepulsionBackend.Exact`` on ``TargetKind.LayoutNd``).

.. autoclass:: egraph.TFdpSolver
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: egraph.FieldFftStats
   :members:
   :undoc-members:
   :show-inheritance:
