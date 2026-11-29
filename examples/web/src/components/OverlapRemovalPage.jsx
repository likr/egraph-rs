import { useCallback, useMemo, useState } from "react";
import { Layout2d, SgdSolver, SolverStatus, TargetKind, prismDistortion } from "egraph";
import { DemoControls } from "./DemoControls";
import { DemoHeader } from "./DemoHeader";
import { GraphCanvas } from "./GraphCanvas";
import { useProgressiveSolver } from "./useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

export function OverlapRemovalPage({
  title,
  shortName,
  citation,
  createSolver,
  extraControls = null,
  extraDeps = [],
}) {
  const [dataset, setDataset] = useState("miserables");
  const [nodeRadius, setNodeRadius] = useState(0.45);
  const [padding, setPadding] = useState(0.05);
  const [seed, setSeed] = useState(4);
  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 500 }), []);

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const layout = Layout2d.init(loaded.numNodes, { seed });
      const sgd = SgdSolver.full(loaded.graph, {
        target: TargetKind.Layout2d,
        iterations: 60,
        eps: 0.1,
        seed,
      });
      sgd.run(layout);
      sgd.free();

      const origLayout = layout.copy();
      const radii = new Float32Array(loaded.numNodes).fill(nodeRadius);
      const solver = createSolver({ radii, padding, seed });

      return {
        graph: loaded.graph,
        layout,
        solver,
        loaded,
        extra: {
          origLayout,
          cleanup: () => origLayout.free(),
        },
        scene: {
          coords: layout.coordsView(),
          numNodes: loaded.numNodes,
          nodes: loaded.nodes,
          links: loaded.links,
          worldNodeRadius: nodeRadius,
        },
      };
    },
    [createSolver, dataset, nodeRadius, padding, seed],
  );

  const onAfterStep = useCallback(
    ({ ctx, solver, layout, scene }) => {
      scene.coords = layout.coordsView();
      const totalStr = ctx.totalIterations != null ? `/${ctx.totalIterations}` : "";
      return `${shortName}: step ${ctx.iteration}${totalStr}, overlaps=${solver.lastOverlapCount} (${SolverStatus[ctx.status]})`;
    },
    [shortName],
  );

  const onCompleteMetrics = useCallback(
    ({ graph, layout, solver, extra }) => {
      const base = computePublishedMetrics(graph, layout, { seed });
      const dist = prismDistortion(extra.origLayout, layout);
      const sigmaDisp = dist.sigmaDisp.toFixed(4);
      const sigmaDist = dist.sigmaDist.toFixed(4);
      dist.free();
      return {
        ...base,
        extra: {
          Overlaps: solver.lastOverlapCount,
          sigmaDisp,
          sigmaDist,
        },
      };
    },
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, nodeRadius, padding, seed, ...extraDeps],
  });

  return (
    <div>
      <DemoHeader
        title={title}
        targetTag="TargetKind.Layout2d"
        citation={citation}
        status={status}
        metrics={metrics}
        elapsedMs={elapsedMs}
      />
      <DemoControls
        dataset={dataset}
        onDatasetChange={setDataset}
        datasets={datasets}
        seed={seed}
        onSeedChange={setSeed}
        playback={playback}
      >
        {extraControls}
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="overlap-radius">
            Node Radius ({nodeRadius.toFixed(2)})
          </label>
          <input
            id="overlap-radius"
            type="range"
            min="0.2"
            max="0.8"
            step="0.05"
            value={nodeRadius}
            onChange={(e) => setNodeRadius(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="overlap-pad">
            Padding ({padding.toFixed(2)})
          </label>
          <input
            id="overlap-pad"
            type="range"
            min="0.0"
            max="0.2"
            step="0.02"
            value={padding}
            onChange={(e) => setPadding(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
