import { useEffect, useMemo, useRef, useState } from "react";
import { normalizeLayout2d } from "egraph";
import { DemoControls } from "./DemoControls";
import { DemoHeader } from "./DemoHeader";
import { GraphCanvas } from "./GraphCanvas";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

export function MdsGeneratorPage({
  title,
  citation,
  createGenerator,
  maxNodes = Infinity,
  supportsPivots = false,
  pivotLabel = "Pivots",
  defaultPivots = 32,
}) {
  const sceneRef = useRef(null);
  const [dataset, setDataset] = useState("miserables");
  const [numPivots, setNumPivots] = useState(defaultPivots);
  const [seed, setSeed] = useState(42);
  const [tick, setTick] = useState(0);
  const [status, setStatus] = useState("computing...");
  const [metrics, setMetrics] = useState(null);
  const [elapsedMs, setElapsedMs] = useState(null);

  const datasets = useMemo(() => getDatasetOptions({ maxNodes }), [maxNodes]);

  useEffect(() => {
    let active = true;
    let cleanupGraph = null;
    let cleanupLayout = null;
    (async () => {
      setMetrics(null);
      setElapsedMs(null);
      setStatus("computing...");
      try {
        const loaded = await loadGraph(dataset, { seed });
        if (!active) {
          loaded.graph.free();
          return;
        }
        cleanupGraph = loaded.graph;
        const t0 = performance.now();
        const effPivots = Math.min(numPivots, loaded.numNodes);
        const gen = createGenerator({ numPivots: effPivots, seed });
        const layout = gen.generate(cleanupGraph);
        gen.free();
        cleanupLayout = layout;
        normalizeLayout2d(layout, 1.0, seed);
        const dt = performance.now() - t0;

        sceneRef.current = {
          coords: layout.copyCoords(),
          numNodes: loaded.numNodes,
          nodes: loaded.nodes,
          links: loaded.links,
          nodeRadius: loaded.numNodes > 200 ? 2.6 : 5,
        };
        setElapsedMs(dt);
        setMetrics(computePublishedMetrics(cleanupGraph, layout, { seed }));
        setStatus(`${title} completed (${loaded.numNodes} nodes)`);
        setTick((t) => t + 1);
      } catch (err) {
        if (active) setStatus(`Error: ${err.message}`);
      } finally {
        cleanupLayout?.free();
        cleanupGraph?.free();
      }
    })();
    return () => {
      active = false;
    };
  }, [createGenerator, dataset, numPivots, seed, title]);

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
      >
        {supportsPivots && (
          <div className="control-group">
            <label className="label is-small mb-1" htmlFor="mds-pivots">
              {pivotLabel} ({numPivots})
            </label>
            <input
              id="mds-pivots"
              type="range"
              min="8"
              max="100"
              step="4"
              value={numPivots}
              onChange={(e) => setNumPivots(Number(e.target.value))}
            />
          </div>
        )}
      </DemoControls>
      <GraphCanvas sceneRef={sceneRef} tick={tick} />
    </div>
  );
}
