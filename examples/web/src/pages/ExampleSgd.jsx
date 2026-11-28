import { useCallback, useMemo, useState } from "react";
import {
  Layout2d,
  OrtmannPivotStrategy,
  SgdScheduleKind,
  SgdSolver,
  SolverStatus,
  TargetKind,
  computeResistanceEmbedding,
} from "egraph";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const SGD_METHODS = [
  { value: "full", label: "Full Stress (Zheng 2019)" },
  { value: "ortmann", label: "Ortmann Sparse Stress (2016)" },
  { value: "omega", label: "Omega Resistance SGD (Onoue 2025)" },
];

const SCHEDULE_OPTIONS = [
  { value: SgdScheduleKind.Exponential, label: "Exponential" },
  { value: SgdScheduleKind.Linear, label: "Linear" },
  { value: SgdScheduleKind.Quadratic, label: "Quadratic" },
  { value: SgdScheduleKind.Reciprocal, label: "Reciprocal" },
  { value: SgdScheduleKind.Constant, label: "Constant" },
  { value: SgdScheduleKind.Squared, label: "Squared" },
];

const PIVOT_OPTIONS = [
  { value: OrtmannPivotStrategy.MaxminSp, label: "MaxminSp" },
  { value: OrtmannPivotStrategy.KmeansSp, label: "KmeansSp" },
  { value: OrtmannPivotStrategy.MaxminRandomSp, label: "MaxminRandomSp" },
];

export function ExampleSgd() {
  const [dataset, setDataset] = useState("miserables");
  const [method, setMethod] = useState("full");
  const [scheduleKind, setScheduleKind] = useState(SgdScheduleKind.Exponential);
  const [pivotStrategy, setPivotStrategy] = useState(OrtmannPivotStrategy.MaxminSp);
  const [kNeighbors, setKNeighbors] = useState(24);
  const [seed, setSeed] = useState(1);

  const datasets = useMemo(
    () => getDatasetOptions({ maxNodes: method === "full" ? 1200 : Infinity }),
    [method],
  );

  const handleMethodChange = (nextMethod) => {
    setMethod(nextMethod);
    if (nextMethod === "full") {
      const allowed = getDatasetOptions({ maxNodes: 1200 });
      if (!allowed.some((d) => d.id === dataset)) {
        setDataset("miserables");
      }
    }
  };

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const layout = Layout2d.init(loaded.numNodes, { seed });
      let solver;
      if (method === "ortmann") {
        solver = SgdSolver.ortmannSparseStress(loaded.graph, {
          target: TargetKind.Layout2d,
          numPivots: Math.min(100, loaded.numNodes),
          pivotStrategy,
          iterations: 100,
          eps: 0.1,
          seed,
        });
      } else if (method === "omega") {
        const embDim = Math.min(8, Math.max(2, loaded.numNodes - 2));
        const emb = computeResistanceEmbedding(loaded.graph, { dim: embDim, seed });
        const coords = emb.coords();
        const effDim = emb.dim;
        emb.free();
        solver = SgdSolver.omega(loaded.graph, coords, effDim, {
          target: TargetKind.Layout2d,
          k: Math.min(kNeighbors, Math.max(2, loaded.numNodes - 1)),
          minDist: 0.1,
          iterations: 100,
          kind: scheduleKind,
          eps: 0.1,
          seed,
        });
      } else {
        solver = SgdSolver.full(loaded.graph, {
          target: TargetKind.Layout2d,
          iterations: 100,
          kind: scheduleKind,
          eps: 0.1,
          seed,
        });
      }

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
    [dataset, method, scheduleKind, pivotStrategy, kNeighbors, seed],
  );

  const onAfterStep = useCallback(
    ({ ctx, layout, scene }) => {
      scene.coords = layout.coordsView();
      return `SGD (${method}): iteration ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
    },
    [method],
  );

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, method, scheduleKind, pivotStrategy, kNeighbors, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Stress & Resistance SGD"
        targetTag="TargetKind.Layout2d"
        citation="Zheng et al. (2019); Ortmann et al. (2016); Onoue (2025)"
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
          <label className="label is-small mb-1" htmlFor="sgd-method">
            Solver Variant
          </label>
          <div className="select is-small">
            <select
              id="sgd-method"
              value={method}
              onChange={(e) => handleMethodChange(e.target.value)}
            >
              {SGD_METHODS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        {method !== "ortmann" ? (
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
        ) : (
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
        )}
        {method === "omega" && (
          <div className="control-group">
            <label className="label is-small mb-1" htmlFor="sgd-k">
              Omega k ({kNeighbors})
            </label>
            <input
              id="sgd-k"
              type="range"
              min="8"
              max="48"
              step="4"
              value={kNeighbors}
              onChange={(e) => setKNeighbors(Number(e.target.value))}
            />
          </div>
        )}
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
