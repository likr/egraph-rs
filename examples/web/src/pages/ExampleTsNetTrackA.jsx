import { useEffect, useRef, useState } from "react";
import {
  MetricTarget,
  PivotMds,
  SolverStatus,
  TsNetBackend,
  TsNetSolver,
  evaluateMetrics,
  runProgressive,
} from "egraph";
import { GraphCanvas } from "../components/GraphCanvas";
import { loadEmbeddedGraph } from "../graphUtils";

export function ExampleTsNetTrackA() {
  const sceneRef = useRef(null);
  const [dataset, setDataset] = useState("lesmis");
  const [tick, setTick] = useState(0);
  const [status, setStatus] = useState("initializing...");

  useEffect(() => {
    const ac = new AbortController();
    let graph = null;
    let layout = null;
    let solver = null;

    (async () => {
      try {
        const loaded = await loadEmbeddedGraph(dataset);
        if (ac.signal.aborted) {
          loaded.graph.free();
          return;
        }
        graph = loaded.graph;
        const mds = new PivotMds({ numPivots: 32, seed: 42, targetStd: 1.0 });
        layout = mds.generate(graph);
        mds.free();
        solver = TsNetSolver.pure2Hop(graph, {
          backend: TsNetBackend.FitFft,
          stages: [
            { iterations: 120, exaggeration: 4.0, lambdaKl: 1.0, lambdaC: 0.1, lambdaR: 0.0 },
            { iterations: 80, exaggeration: 1.0, lambdaKl: 1.0, lambdaC: 0.01, lambdaR: 0.0 },
            { iterations: 150, exaggeration: 1.0, lambdaKl: 1.0, lambdaC: 0.0, lambdaR: 0.0 },
          ],
          seed: 42,
        });
        sceneRef.current = {
          coords: layout.coordsView(),
          numNodes: loaded.numNodes,
          nodes: loaded.nodes,
          links: loaded.links,
          nodeRadius: loaded.numNodes > 200 ? 2.5 : 5,
        };
        setTick((t) => t + 1);

        const t0 = performance.now();
        await runProgressive(
          solver,
          layout,
          (ctx) => {
            sceneRef.current.coords = layout.coordsView();
            setStatus(
              `Track A pure2Hop (${dataset}): step ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`,
            );
            setTick((t) => t + 1);
          },
          { frameBudgetMs: 10, signal: ac.signal },
        );
        const dt = (performance.now() - t0).toFixed(1);
        const report = evaluateMetrics(
          graph,
          layout,
          [MetricTarget.NeighborhoodPreservation2Hop, MetricTarget.ScaleNormalizedStress],
          {
          numPivots: 16,
          numSamples: 128,
          seed: 42,
        });
        const np2 = report.neighborhoodPreservation2Hop?.toFixed(4) ?? "n/a";
        const sns = report.scaleNormalizedStress?.toFixed(4) ?? "n/a";
        report.free();
        setStatus(`Track A completed in ${dt} ms | NP2=${np2}, SNS=${sns}`);
      } catch (err) {
        if (err?.name !== "AbortError") {
          setStatus(`Error: ${err.message}`);
        }
      }
    })();

    return () => {
      ac.abort();
      solver?.free();
      layout?.free();
      graph?.free();
    };
  }, [dataset]);

  return (
    <div>
      <div className="graph-status-bar">
        <span className="tag is-primary is-medium">Track A: TsNetSolver.pure2Hop (fitFft + runProgressive)</span>
        <div className="select is-small">
          <select value={dataset} onChange={(e) => setDataset(e.target.value)}>
            <option value="lesmis">lesmis (77 nodes)</option>
            <option value="3_elt">3_elt (4,720 nodes)</option>
            <option value="1138_bus">1138_bus (1,138 nodes)</option>
          </select>
        </div>
        <span className="tag is-light">{status}</span>
      </div>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
