import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as d3 from "d3";
import {
  ManifoldKind,
  ManifoldLayout2d,
  SgdSolver,
  SolverStatus,
  TargetKind,
  runProgressive,
} from "egraph";
import { CITATIONS } from "../citations";
import { DemoControls } from "../components/DemoControls";
import { DemoHeader } from "../components/DemoHeader";
import { computePublishedMetrics, getDatasetOptions, loadGraph } from "../graphUtils";

function recenter(cx, cy, x, y) {
  const dx = x - cx;
  const dy = y - cy;
  const dr = 1 - cx * x - cy * y;
  const di = cy * x - cx * y;
  const d = dr * dr + di * di;
  return [(dr * dx + di * dy) / d, (dr * dy - di * dx) / d];
}

function projectLinks(nodes, links, displayR) {
  for (const link of links) {
    const { x: x1, y: y1 } = nodes[link.source];
    const { x: x2, y: y2 } = nodes[link.target];
    const b1 = (x1 * x1 + y1 * y1 + displayR * displayR) / 2;
    const b2 = (x2 * x2 + y2 * y2 + displayR * displayR) / 2;
    const d = x1 * y2 - y1 * x2;
    if (Math.abs(d) > 1e-6) {
      const cx = (link.cx = (y2 * b1 - y1 * b2) / d);
      const cy = (link.cy = (x1 * b2 - x2 * b1) / d);
      const radSq = cx * cx + cy * cy - displayR * displayR;
      link.r = radSq > 0 ? Math.sqrt(radSq) : 0;
    } else {
      link.r = 0;
    }
    link.x1 = x1;
    link.y1 = y1;
    link.x2 = x2;
    link.y2 = y2;
  }
}

export function ExampleHyperbolicGeometry() {
  const svgRef = useRef(null);
  const stateRef = useRef({ graph: null, manifold: null, solver: null, ac: null, loaded: null, t0: 0 });
  const [dataset, setDataset] = useState("hyperbolic_tree");
  const [iterations, setIterations] = useState(80);
  const [seed, setSeed] = useState(4);
  const [restartNonce, setRestartNonce] = useState(0);
  const [scene, setScene] = useState({ nodes: [], links: [] });
  const [status, setStatus] = useState("initializing...");
  const [metrics, setMetrics] = useState(null);
  const [elapsedMs, setElapsedMs] = useState(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isFinished, setIsFinished] = useState(false);

  const datasets = useMemo(() => getDatasetOptions({ maxNodes: 500 }), []);
  const displayR = 500;
  const margin = 50;

  useEffect(() => {
    const drag = d3.drag().on("drag", (event) => {
      const cx = -event.dx / displayR;
      const cy = -event.dy / displayR;
      setScene((prev) => {
        const nodes = prev.nodes.map((node) => {
          const [x, y] = recenter(cx, cy, node.x / displayR, node.y / displayR);
          return { ...node, x: x * displayR, y: y * displayR };
        });
        const links = prev.links.map((l) => ({ ...l }));
        projectLinks(nodes, links, displayR);
        return { nodes, links };
      });
    });
    d3.select(svgRef.current).call(drag);
  }, []);

  const syncFrame = useCallback(
    (ctx, loaded, manifold) => {
      const raw = manifold.coordsView();
      const nodes = loaded.nodes.map((node, i) => ({
        ...node,
        x: raw[2 * i] * displayR,
        y: raw[2 * i + 1] * displayR,
      }));
      const links = loaded.links.map((l) => ({ ...l }));
      projectLinks(nodes, links, displayR);
      setScene({ nodes, links });
      setStatus(
        `Hyperbolic Poincaré SGD: ${ctx.iteration}/${ctx.totalIterations} (${SolverStatus[ctx.status]})`,
      );
    },
    [displayR],
  );

  const launchLoop = useCallback(
    async (st, ac) => {
      setIsRunning(true);
      try {
        await runProgressive(
          st.solver,
          st.manifold,
          (ctx) => {
            if (!ac.signal.aborted) syncFrame(ctx, st.loaded, st.manifold);
          },
          { frameBudgetMs: 10, signal: ac.signal },
        );
        if (!ac.signal.aborted) {
          setIsRunning(false);
          setIsFinished(true);
          setElapsedMs(performance.now() - st.t0);
          setMetrics(
            computePublishedMetrics(st.graph, st.manifold, {
              isManifold: true,
              manifoldKind: ManifoldKind.HyperbolicPoincare,
              seed,
            }),
          );
        }
      } catch (err) {
        if (err?.name !== "AbortError") {
          setIsRunning(false);
          setStatus(`Error: ${err.message}`);
        }
      }
    },
    [seed, syncFrame],
  );

  useEffect(() => {
    const ac = new AbortController();
    stateRef.current.ac = ac;
    setMetrics(null);
    setElapsedMs(null);
    setIsFinished(false);
    setIsRunning(false);
    setStatus("initializing...");

    (async () => {
      try {
        const loaded = await loadGraph(dataset, { seed });
        if (ac.signal.aborted) {
          loaded.graph.free();
          return;
        }
        const manifold = ManifoldLayout2d.hyperbolicPoincare(loaded.numNodes);
        for (let i = 0; i < loaded.numNodes; i++) {
          const ang = (2 * Math.PI * i) / loaded.numNodes;
          const r = 0.08 * (1 + (i % 4)) * 0.25;
          manifold.setPoint(i, r * Math.cos(ang), r * Math.sin(ang));
        }
        const solver = SgdSolver.full(loaded.graph, {
          target: TargetKind.Manifold2d,
          iterations,
          eps: 0.1,
          seed,
        });
        const st = stateRef.current;
        st.graph = loaded.graph;
        st.manifold = manifold;
        st.solver = solver;
        st.loaded = loaded;
        st.t0 = performance.now();
        await launchLoop(st, ac);
      } catch (err) {
        if (err?.name !== "AbortError") setStatus(`Error: ${err.message}`);
      }
    })();

    return () => {
      const st = stateRef.current;
      ac.abort();
      st.ac?.abort();
      st.ac = null;
      st.solver?.free();
      st.solver = null;
      st.manifold?.free();
      st.manifold = null;
      st.graph?.free();
      st.graph = null;
      st.loaded = null;
    };
  }, [dataset, iterations, seed, restartNonce, launchLoop]);

  const playback = {
    isRunning,
    isFinished,
    pause: () => {
      stateRef.current.ac?.abort();
      stateRef.current.ac = null;
      setIsRunning(false);
    },
    resume: () => {
      const st = stateRef.current;
      if (!st.solver || st.solver.isFinished || isRunning) return;
      const ac = new AbortController();
      st.ac = ac;
      launchLoop(st, ac);
    },
    stepOnce: () => {
      const st = stateRef.current;
      if (!st.solver || st.solver.isFinished || isRunning) return;
      const nextStatus = st.solver.step(st.manifold);
      syncFrame(
        {
          iteration: st.solver.iteration,
          totalIterations: st.solver.totalIterations,
          status: nextStatus,
        },
        st.loaded,
        st.manifold,
      );
      if (st.solver.isFinished) {
        setIsFinished(true);
        setElapsedMs(performance.now() - st.t0);
        setMetrics(
          computePublishedMetrics(st.graph, st.manifold, {
            isManifold: true,
            manifoldKind: ManifoldKind.HyperbolicPoincare,
            seed,
          }),
        );
      }
    },
    restart: () => setRestartNonce((n) => n + 1),
  };

  const size = (displayR + margin) * 2;
  const showLabels = scene.nodes.length <= 80;
  return (
    <div>
      <DemoHeader
        title="Hyperbolic Poincaré Disk"
        targetTag="TargetKind.Manifold2d"
        hint="Drag disk to recenter"
        citation={CITATIONS.hyperbolicPoincare.full}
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
          <label className="label is-small mb-1" htmlFor="hyp-iters">
            Iterations ({iterations})
          </label>
          <input
            id="hyp-iters"
            type="range"
            min="30"
            max="200"
            step="10"
            value={iterations}
            onChange={(e) => setIterations(Number(e.target.value))}
          />
        </div>
      </DemoControls>
      <div className="graph-canvas-wrap">
        <svg ref={svgRef} style={{ cursor: "move" }} viewBox={`${-margin} ${-margin} ${size} ${size}`}>
          <defs>
            {scene.links.map((link) => {
              const path = d3.path();
              path.moveTo(0, 0);
              path.lineTo(link.x1, link.y1);
              path.lineTo(link.x2, link.y2);
              path.closePath();
              return (
                <clipPath key={`${link.source}:${link.target}`} id={`clip:${link.source}:${link.target}`}>
                  <path d={path.toString()} stroke="#000" strokeWidth={link.strokeWidth} />
                </clipPath>
              );
            })}
          </defs>
          <g transform={`translate(${displayR},${displayR})`}>
            <circle r={displayR} fill="none" stroke="#888" />
            <g>
              {scene.links.map((link) =>
                link.r > 0 ? (
                  <circle
                    key={`${link.source}:${link.target}`}
                    cx={link.cx}
                    cy={link.cy}
                    r={link.r}
                    fill="none"
                    stroke="#999"
                    strokeWidth={link.strokeWidth}
                    opacity="0.55"
                    clipPath={`url(#clip:${link.source}:${link.target})`}
                  />
                ) : (
                  <line
                    key={`${link.source}:${link.target}`}
                    x1={link.x1}
                    y1={link.y1}
                    x2={link.x2}
                    y2={link.y2}
                    stroke="#999"
                    strokeWidth={link.strokeWidth}
                    opacity="0.55"
                  />
                ),
              )}
              {scene.nodes.map((node) => (
                <g key={node.id} transform={`translate(${node.x},${node.y})`}>
                  <circle r="5" fill={node.color} stroke="#fff" strokeWidth="1.5">
                    <title>{node.name}</title>
                  </circle>
                  {showLabels && (
                    <text className="is-unselectable" fontSize="9" dx="7" dy="3">
                      {node.name}
                    </text>
                  )}
                </g>
              ))}
            </g>
          </g>
        </svg>
      </div>
    </div>
  );
}
