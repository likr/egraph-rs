import { useCallback, useMemo, useState } from "react";
import { Layout2d, SgdScheduleKind, SgdSolver, SolverStatus, TargetKind } from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const SCHEDULE_OPTIONS = [
  { value: SgdScheduleKind.Exponential, label: "Exponential" },
  { value: SgdScheduleKind.Linear, label: "Linear" },
  { value: SgdScheduleKind.Quadratic, label: "Quadratic" },
  { value: SgdScheduleKind.Reciprocal, label: "Reciprocal" },
  { value: SgdScheduleKind.Constant, label: "Constant" },
  { value: SgdScheduleKind.Squared, label: "Squared" },
];

export function ExampleSgdRandomPair() {
  const [dataset, setDataset] = useState("miserables");
  const [scheduleKind, setScheduleKind] = useState(SgdScheduleKind.Exponential);
  const [pairsPerNode, setPairsPerNode] = useState(30);
  const [seed, setSeed] = useState(1);
  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 1500 }), []);

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const layout = Layout2d.init(loaded.numNodes, { seed });
      const solver = SgdSolver.randomPair(loaded.graph, {
        target: TargetKind.Layout2d,
        pairsPerNode: Math.min(pairsPerNode, Math.max(2, loaded.numNodes - 1)),
        iterations: 100,
        kind: scheduleKind,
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
    [dataset, pairsPerNode, scheduleKind, seed],
  );

  const onAfterStep = useCallback(({ ctx, layout, scene }) => {
    scene.coords = layout.coordsView();
    return `Random-Pair Stress SGD: iteration ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
  }, []);

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, pairsPerNode, scheduleKind, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Random-Pair Stress SGD"
        targetTag="TargetKind.Layout2d"
        citation={CITATIONS.sgdRandomPair.full}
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
          <label className="label is-small mb-1" htmlFor="sgd-schedule">
            Schedule
          </label>
          <div className="select is-small">
            <select
              id="sgd-schedule"
              value={scheduleKind}
              onChange={(e) => setScheduleKind(Number(e.target.value))}
            >
              {SCHEDULE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="sgd-random-pairs">
            Random pairs / node ({pairsPerNode})
          </label>
          <input
            id="sgd-random-pairs"
            type="range"
            min="8"
            max="60"
            step="4"
            value={pairsPerNode}
            onChange={(e) => setPairsPerNode(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
