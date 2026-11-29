import { useCallback, useMemo, useState } from "react";
import {
  Layout2d,
  SolverStatus,
  StressMajorizationBackend,
  StressMajorizationSolver,
  TargetKind,
} from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const BACKEND_OPTIONS = [
  { value: StressMajorizationBackend.EuclideanPcg, label: "EuclideanPcg" },
  { value: StressMajorizationBackend.GeodesicGradient, label: "GeodesicGradient" },
];

export function ExampleStressMajorization() {
  const [dataset, setDataset] = useState("miserables");
  const [backend, setBackend] = useState(StressMajorizationBackend.EuclideanPcg);
  const [maxIterations, setMaxIterations] = useState(100);
  const [seed, setSeed] = useState(7);
  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 500 }), []);

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const layout = Layout2d.init(loaded.numNodes, { seed });
      const solver = StressMajorizationSolver.fromGraph(loaded.graph, {
        target: TargetKind.Layout2d,
        backend,
        epsilon: 1e-5,
        maxIterations,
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
          nodeRadius: loaded.numNodes > 200 ? 3 : 5,
        },
      };
    },
    [dataset, backend, maxIterations, seed],
  );

  const onAfterStep = useCallback(({ ctx, solver, layout, scene }) => {
    scene.coords = layout.coordsView();
    const stress = solver.lastStress;
    const stressStr = typeof stress === "number" ? `, stress=${stress.toFixed(2)}` : "";
    return `Stress Majorization: step ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]}${stressStr})`;
  }, []);

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, backend, maxIterations, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Stress Majorization"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.stressMajorization.full}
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
          <label className="label is-small mb-1" htmlFor="sm-backend">
            Backend
          </label>
          <div className="select is-small">
            <select
              id="sm-backend"
              value={backend}
              onChange={(e) => setBackend(Number(e.target.value))}
            >
              {BACKEND_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="sm-iters">
            Max Iters ({maxIterations})
          </label>
          <input
            id="sm-iters"
            type="range"
            min="30"
            max="250"
            step="10"
            value={maxIterations}
            onChange={(e) => setMaxIterations(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
