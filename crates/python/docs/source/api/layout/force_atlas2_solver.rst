ForceAtlas2Solver
=================

Cooperative ForceAtlas2 continuous force-directed placement solver supporting ``target=TargetKind.Layout2d | TargetKind.Layout3d | TargetKind.LayoutNd`` with ``backend=ForceBackend.BarnesHut | ForceBackend.Exact`` (``ForceBackend.Auto`` resolves to ``ForceBackend.BarnesHut`` on ``TargetKind.Layout2d`` / ``TargetKind.Layout3d`` and ``ForceBackend.Exact`` on ``TargetKind.LayoutNd``) and ForceAtlas2 logarithmic attraction mode (``linlog_mode``, Jacomy et al. 2014, distinct from Noack 2007 true LinLog ``LinLogSolver``).

.. autoclass:: egraph.ForceAtlas2Solver
   :members:
   :undoc-members:
   :show-inheritance:
