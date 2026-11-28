import { useCallback, useMemo, useState } from "react";
import {
  FieldRepulsionBackend,
  ForceAtlas2Solver,
  ForceBackend,
  PivotMds,
  RdMds,
  SgdSolver,
  SnapTFdpSolver,
  SolverStatus,
  TFdpSolver,
  TargetKind,
  TsNetBackend,
  TsNetSolver,
} from "egraph";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { GraphCanvas3d } from "../components/GraphCanvas3d";
import { useProgressiveSolver } from "../components/useProgressiveSolver";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

const SOLVERS_3D = [
  { id: "force_atlas2", label: "ForceAtlas2 (BarnesHut 3D)", iterative: true },
  { id: "t_fdp", label: "t-FDP (BarnesHut 3D)", iterative: true },
  { id: "tsnet", label: "tsNET (BarnesHut 3D)", iterative: true },
  { id: "snap_t_fdp", label: "SNAP-tFDP (3D)", iterative: true },
  { id: "ortmann", label: "Ortmann Sparse Stress (3D)", iterative: true },
  { id: "pivot_mds", label: "PivotMDS (3D Generator)", iterative: false },
  { id: "rd_mds", label: "RDMDS (3D Generator)", iterative: false },
];

export function ExampleLayout3d() {
  const [dataset, setDataset] = useState("miserables");
  const [solverKind, setSolverKind] = useState("force_atlas2");
  const [seed, setSeed] = useState(42);
  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 3000 }), []);
  const selectedMeta = SOLVERS_3D.find((s) => s.id === solverKind) ?? SOLVERS_3D[0];

  const setupFn = useCallback(
    async (signal) => {
      const loaded = await loadGraph(dataset, { seed });
      if (signal.aborted) {
        loaded.graph.free();
        return null;
      }
      const graph = loaded.graph;

      let layout;
      if (solverKind === "rd_mds") {
        const gen = new RdMds({ target: TargetKind.Layout3d, seed });
        layout = gen.generate(graph);
        gen.free();
      } else {
        const gen = new PivotMds({
          target: TargetKind.Layout3d,
          numPivots: Math.min(32, loaded.numNodes),
          seed,
          targetStd: 1.0,
        });
        layout = gen.generate(graph);
        gen.free();
      }

      let solver = null;
      if (solverKind === "force_atlas2") {
        solver = new ForceAtlas2Solver(graph, {
          target: TargetKind.Layout3d,
          backend: ForceBackend.BarnesHut,
          iterations: 180,
          seed,
        });
      } else if (solverKind === "t_fdp") {
        solver = new TFdpSolver(graph, {
          target: TargetKind.Layout3d,
          backend: FieldRepulsionBackend.BarnesHut,
          iterations: 180,
          seed,
        });
      } else if (solverKind === "tsnet") {
        const effK = Math.min(20, Math.max(2, loaded.numNodes - 1));
        solver = TsNetSolver.fromGraphPartialBfs(graph, {
          target: TargetKind.Layout3d,
          backend: TsNetBackend.BarnesHut,
          k: effK,
          uniformPerplexity: Math.min(8, Math.max(1.5, (loaded.numNodes - 1) * 0.5)),
          stageIterations: [100, 60, 120],
          seed,
        });
      } else if (solverKind === "snap_t_fdp") {
        solver = new SnapTFdpSolver(graph, {
          target: TargetKind.Layout3d,
          iterations: 180,
          seed,
        });
      } else if (solverKind === "ortmann") {
        solver = SgdSolver.ortmannSparseStress(graph, {
          target: TargetKind.Layout3d,
          numPivots: Math.min(80, loaded.numNodes),
          iterations: 100,
          seed,
        });
      }

      return {
        graph,
        layout,
        solver,
        loaded,
        immediate: solver === null,
        initialStatus:
          solver === null
            ? `${selectedMeta.label} completed (${loaded.numNodes} nodes)`
            : undefined,
        scene: {
          coords: layout.coordsView(),
          numNodes: loaded.numNodes,
          nodes: loaded.nodes,
          links: loaded.links,
          nodeRadius: loaded.numNodes > 200 ? 3 : 5.5,
        },
      };
    },
    [dataset, solverKind, seed, selectedMeta.label],
  );

  const onAfterStep = useCallback(
    ({ ctx, layout, scene }) => {
      scene.coords = layout.coordsView();
      return `${selectedMeta.label}: step ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`;
    },
    [selectedMeta.label],
  );

  const onCompleteMetrics = useCallback(
    ({ graph, layout }) => computePublishedMetrics(graph, layout, { is3d: true, seed }),
    [seed],
  );

  const { sceneRef, tick, status, metrics, elapsedMs, playback } = useProgressiveSolver({
    setupFn,
    onAfterStep,
    onCompleteMetrics,
    deps: [dataset, solverKind, seed],
  });

  return (
    <div>
      <DemoHeader
        title="3D Graph Layout (Layout3d & ArenaOctree3d)"
        targetTag="TargetKind.Layout3d"
        citation="Drag to orbit, scroll to zoom"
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
        playback={selectedMeta.iterative ? playback : null}
      >
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="layout3d-solver">
            3D Algorithm
          </label>
          <div className="select is-small">
            <select
              id="layout3d-solver"
              value={solverKind}
              onChange={(e) => setSolverKind(e.target.value)}
            >
              {SOLVERS_3D.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </DemoControls>
      <GraphCanvas3d sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
