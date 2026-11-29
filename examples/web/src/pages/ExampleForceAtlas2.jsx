import { useCallback, useMemo, useState } from "react";
import { ForceAtlas2Solver, ForceBackend, PivotMds, SolverStatus, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const BACKEND_OPTIONS = [
  { value: ForceBackend.BarnesHut, label: "BarnesHut" },
  { value: ForceBackend.Exact, label: "Exact" },
];

export function ExampleForceAtlas2() {
  const [dataset, setDataset] = useState("miserables");
  const [backend, setBackend] = useState(ForceBackend.BarnesHut);
  const [linlogMode, setLinlogMode] = useState(false);
  const [strongGravity, setStrongGravity] = useState(false);
  const [gravity, setGravity] = useState(1.0);
  const [preventOverlap, setPreventOverlap] = useState(false);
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

      const solver = new ForceAtlas2Solver(loaded.graph, {
        target: TargetKind.Layout2d,
        backend,
        iterations: 200,
        linlogMode,
        strongGravity,
        gravity,
        preventOverlap,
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
    [dataset, backend, linlogMode, strongGravity, gravity, preventOverlap, seed],
  );

  const onAfterStep = useCallback(
    ({ ctx, layout, scene }) => {
      scene.coords = layout.coordsView();
      return `ForceAtlas2 (${ForceBackend[backend]}): step ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
    },
    [backend],
  );

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, backend, linlogMode, strongGravity, gravity, preventOverlap, seed],
  });

  return (
    <div>
      <DemoHeader
        title="ForceAtlas2"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.forceAtlas2.full}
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
          <label className="label is-small mb-1" htmlFor="fa2-backend">
            Backend
          </label>
          <div className="select is-small">
            <select
              id="fa2-backend"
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
          <label className="label is-small mb-1" htmlFor="fa2-gravity">
            Gravity ({gravity.toFixed(1)})
          </label>
          <input
            id="fa2-gravity"
            type="range"
            min="0.1"
            max="5.0"
            step="0.2"
            value={gravity}
            onChange={(e) => setGravity(Number(e.target.value))}
          />
        </div>
        <div className="control-group">
          <label className="label is-small mb-1">Options</label>
          <div className="is-flex is-flex-wrap-wrap" style={{ gap: "0.6rem" }}>
            <label className="checkbox is-size-7">
              <input
                type="checkbox"
                checked={linlogMode}
                onChange={(e) => setLinlogMode(e.target.checked)}
              />{" "}
              LinLog
            </label>
            <label className="checkbox is-size-7">
              <input
                type="checkbox"
                checked={strongGravity}
                onChange={(e) => setStrongGravity(e.target.checked)}
              />{" "}
              Strong Gravity
            </label>
            <label className="checkbox is-size-7">
              <input
                type="checkbox"
                checked={preventOverlap}
                onChange={(e) => setPreventOverlap(e.target.checked)}
              />{" "}
              Prevent Overlap
            </label>
          </div>
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
