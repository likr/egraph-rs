import { useCallback, useMemo, useState } from "react";
import { Layout2d, OrtmannPivotStrategy, SgdSolver, SolverStatus, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const PIVOT_OPTIONS = [
  { value: OrtmannPivotStrategy.MaxminSp, label: "MaxminSp" },
  { value: OrtmannPivotStrategy.KmeansSp, label: "KmeansSp" },
  { value: OrtmannPivotStrategy.MaxminRandomSp, label: "MaxminRandomSp" },
];

export function ExampleSgdOrtmann() {
  const [dataset, setDataset] = useState("miserables");
  const [pivotStrategy, setPivotStrategy] = useState(OrtmannPivotStrategy.MaxminSp);
  const [numPivots, setNumPivots] = useState(100);
  const [seed, setSeed] = useState(1);
  const datasets = useMemo(() => getDatasetOptions(), []);

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const layout = Layout2d.init(loaded.numNodes, { seed });
      const solver = SgdSolver.ortmannSparseStress(loaded.graph, {
        target: TargetKind.Layout2d,
        numPivots: Math.min(numPivots, loaded.numNodes),
        pivotStrategy,
        iterations: 100,
        eps: 0.1,
        seed,
      });
      return {
        graph: loaded.graph,
        layout,
        solver,
        loaded,
        scene: {
          coords: layout.coordsView(),
          numNodes: loaded.numNodes,
          nodes: loaded.nodes,
          links: loaded.links,
          nodeRadius: loaded.numNodes > 200 ? 2.6 : 5,
        },
      };
    },
    [dataset, numPivots, pivotStrategy, seed],
  );

  const onAfterStep = useCallback(({ ctx, layout, scene }) => {
    scene.coords = layout.coordsView();
    return `Ortmann Sparse-Stress SGD: iteration ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
  }, []);

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, numPivots, pivotStrategy, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Ortmann Sparse-Stress SGD"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.sgdOrtmann.full}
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
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="sgd-pivot">
            Pivot Strategy
          </label>
          <div className="select is-small">
            <select
              id="sgd-pivot"
              value={pivotStrategy}
              onChange={(e) => setPivotStrategy(Number(e.target.value))}
            >
              {PIVOT_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="sgd-pivots">
            Pivots ({numPivots})
          </label>
          <input
            id="sgd-pivots"
            type="range"
            min="20"
            max="200"
            step="10"
            value={numPivots}
            onChange={(e) => setNumPivots(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
