import { useCallback, useMemo, useState } from "react";
import {
  ForbidOverlapRemoval,
  ForbidVariant,
  GTreeOverlapRemoval,
  Layout2d,
  PrismOverlapRemoval,
  SgdSolver,
  SolverStatus,
  TargetKind,
  prismDistortion,
} from "egraph";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas } from "../components/GraphCanvas";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const METHODS = [
  { id: "prism", label: "PRISM (Gansner & Hu 2010)" },
  { id: "forbid", label: "FORBID (Giovannangeli et al. 2023)" },
  { id: "gtree", label: "GTree (Nachmanson et al. 2016)" },
];

const FORBID_VARIANTS = [
  { value: ForbidVariant.Forbid, label: "Forbid" },
  { value: ForbidVariant.ForbidPrime, label: "ForbidPrime" },
  { value: ForbidVariant.SparseForbid, label: "SparseForbid" },
];

export function ExamplePrismOverlapRemoval() {
  const [dataset, setDataset] = useState("miserables");
  const [method, setMethod] = useState("prism");
  const [forbidVariant, setForbidVariant] = useState(ForbidVariant.Forbid);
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
      let solver;
      if (method === "forbid") {
        solver = ForbidOverlapRemoval.fromRadii(radii, {
          variant: forbidVariant,
          padding,
          seed,
        });
      } else if (method === "gtree") {
        solver = GTreeOverlapRemoval.fromRadii(radii, {
          maxIterations: 100,
          padding,
          seed,
        });
      } else {
        solver = PrismOverlapRemoval.fromRadii(radii, {
          maxIterations: 80,
          padding,
          seed,
        });
      }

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
    [dataset, method, forbidVariant, nodeRadius, padding, seed],
  );

  const onAfterStep = useCallback(
    ({ ctx, solver, layout, scene }) => {
      scene.coords = layout.coordsView();
      const totalStr = ctx.totalIterations != null ? `/${ctx.totalIterations}` : "";
      return `${method.toUpperCase()}: step ${ctx.iteration}${totalStr}, overlaps=${solver.lastOverlapCount} (${SolverStatus[ctx.status]})`;
    },
    [method],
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
    deps: [dataset, method, forbidVariant, nodeRadius, padding, seed],
  });

  return (
    <div>
      <DemoHeader
        title="Node Overlap Removal (PRISM / FORBID / GTree)"
        targetTag="LayoutTransform"
        citation="Gansner & Hu (2010); Nachmanson et al. (2016); Giovannangeli et al. (2023)"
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
          <label className="label is-small mb-1" htmlFor="overlap-method">
            Algorithm
          </label>
          <div className="select is-small">
            <select
              id="overlap-method"
              value={method}
              onChange={(e) => setMethod(e.target.value)}
            >
              {METHODS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        {method === "forbid" && (
          <div className="control-group">
            <label className="label is-small mb-1" htmlFor="forbid-variant">
              Variant
            </label>
            <div className="select is-small">
              <select
                id="forbid-variant"
                value={forbidVariant}
                onChange={(e) => setForbidVariant(Number(e.target.value))}
              >
                {FORBID_VARIANTS.map((v) => (
                  <option key={v.value} value={v.value}>
                    {v.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}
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
