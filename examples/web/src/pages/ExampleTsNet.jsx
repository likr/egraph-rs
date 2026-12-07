import { useCallback, useMemo, useState } from "react";
import { PivotMds, SolverStatus, TargetKind, TsNetBackend, TsNetSolver, tsnetLinearLr } from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const BACKEND_OPTIONS = [
  { value: TsNetBackend.FitFft, label: "FitFft (FIt-SNE)" },
  { value: TsNetBackend.LinearFft, label: "LinearFft (L-tsNET)" },
  { value: TsNetBackend.BarnesHut, label: "BarnesHut (BH-tsNET)" },
  { value: TsNetBackend.Exact, label: "Exact" },
];

export function ExampleTsNet() {
  const [dataset, setDataset] = useState("miserables");
  const [backend, setBackend] = useState(TsNetBackend.FitFft);
  const [k, setK] = useState(24);
  const [uniformPerplexity, setUniformPerplexity] = useState(8);
  const [exaggeration, setExaggeration] = useState(4.0);
  const [seed, setSeed] = useState(42);
  const datasets = useMemo(() => getDatasetOptions(), []);

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const mds = new PivotMds({
        target: TargetKind.Layout2d,
        numPivots: Math.min(32, loaded.numNodes),
        seed,
        targetStd: 1.0,
      });
      const layout = mds.generate(loaded.graph);
      mds.free();

      const effK = Math.min(k, Math.max(2, loaded.numNodes - 1));
      const effPerp = Math.min(uniformPerplexity, Math.max(1.5, (loaded.numNodes - 1) * 0.5));
      const solver = TsNetSolver.fromGraphPartialBfs(loaded.graph, {
        target: TargetKind.Layout2d,
        backend,
        k: effK,
        uniformPerplexity: effPerp,
        stageIterations: [120, 80, 150],
        exaggeration,
        learningRate: tsnetLinearLr(loaded.numNodes),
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
    [dataset, backend, k, uniformPerplexity, exaggeration, seed],
  );

  const onAfterStep = useCallback(({ ctx, solver, layout, scene }) => {
    scene.coords = layout.coordsView();
    const backendName = TsNetBackend[solver.resolvedBackend] ?? backend;
    return `tsNET (${backendName}) stage ${solver.stageIndex + 1}/3: step ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
  }, [backend]);

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, backend, k, uniformPerplexity, exaggeration, seed],
  });

  return (
    <div>
      <DemoHeader
        title="tsNET (Partial-BFS k-NN)"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.tsnet.full}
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
          <label className="label is-small mb-1" htmlFor="tsnet-backend">
            Backend
          </label>
          <div className="select is-small">
            <select
              id="tsnet-backend"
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
          <label className="label is-small mb-1" htmlFor="tsnet-k">
            k ({k})
          </label>
          <input
            id="tsnet-k"
            type="range"
            min="6"
            max="48"
            step="2"
            value={k}
            onChange={(e) => setK(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="tsnet-perp">
            Perplexity ({uniformPerplexity})
          </label>
          <input
            id="tsnet-perp"
            type="range"
            min="3"
            max="25"
            step="1"
            value={uniformPerplexity}
            onChange={(e) => setUniformPerplexity(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="tsnet-exag">
            Exaggeration ({exaggeration})
          </label>
          <input
            id="tsnet-exag"
            type="range"
            min="1"
            max="12"
            step="0.5"
            value={exaggeration}
            onChange={(e) => setExaggeration(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
