import { useCallback, useEffect, useRef, useState } from "react";
import { SolverStatus, runProgressive } from "egraph";

export function useProgressiveSolver({ setupFn, onAfterStep, onCompleteMetrics, deps }) {
  const sceneRef = useRef(null);
  const stateRef = useRef({
    graph: null,
    layout: null,
    solver: null,
    extra: null,
    ac: null,
    startTime: 0,
    initialElapsedMs: null,
    loaded: null,
  });
  const [tick, setTick] = useState(0);
  const [status, setStatus] = useState("initializing...");
  const [metrics, setMetrics] = useState(null);
  const [elapsedMs, setElapsedMs] = useState(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isFinished, setIsFinished] = useState(false);
  const [restartNonce, setRestartNonce] = useState(0);

  const cleanup = useCallback(() => {
    const st = stateRef.current;
    st.ac?.abort();
    st.ac = null;
    st.solver?.free?.();
    st.solver = null;
    st.layout?.free?.();
    st.layout = null;
    st.graph?.free?.();
    st.graph = null;
    if (typeof st.extra?.cleanup === "function") {
      st.extra.cleanup();
    } else if (typeof st.extra?.free === "function") {
      st.extra.free();
    } else if (Array.isArray(st.extra)) {
      st.extra.forEach((x) => x?.free?.());
    }
    st.extra = null;
    st.loaded = null;
  }, []);

  const finalizeRun = useCallback(
    (st) => {
      setIsRunning(false);
      setIsFinished(true);
      const dt = st.initialElapsedMs ?? performance.now() - st.startTime;
      setElapsedMs(dt);
      if (onCompleteMetrics && st.graph && st.layout) {
        try {
          const m = onCompleteMetrics({
            graph: st.graph,
            layout: st.layout,
            solver: st.solver,
            loaded: st.loaded,
            extra: st.extra,
          });
          setMetrics(m);
        } catch (err) {
          setStatus(`Error: ${err.message}`);
        }
      }
      // Re-acquire zero-copy WASM views after onCompleteMetrics, because metric evaluation
      // can allocate inside WebAssembly and trigger memory.grow(), detaching prior views.
      if (sceneRef.current && st.layout) {
        sceneRef.current.coords = st.layout.coordsView();
      }
      if (
        sceneRef.current?.bundled &&
        typeof st.extra?.targetBuffer?.edgeOffsetsView === "function" &&
        typeof st.extra?.targetBuffer?.pointsView === "function"
      ) {
        sceneRef.current.bundled = {
          offsets: st.extra.targetBuffer.edgeOffsetsView(),
          points: st.extra.targetBuffer.pointsView(),
        };
      }
      setTick((t) => t + 1);
    },
    [onCompleteMetrics],
  );

  const launchLoop = useCallback(
    async (st, ac) => {
      setIsRunning(true);
      try {
        const finalCtx = await runProgressive(
          st.solver,
          st.extra?.targetBuffer ?? st.layout,
          (ctx) => {
            if (ac.signal.aborted) return;
            const label = onAfterStep
              ? onAfterStep({
                  ctx,
                  solver: st.solver,
                  layout: st.layout,
                  graph: st.graph,
                  scene: sceneRef.current,
                  extra: st.extra,
                  loaded: st.loaded,
                })
              : null;
            if (!onAfterStep && sceneRef.current && st.layout) {
              sceneRef.current.coords = st.layout.coordsView();
            }
            const totalStr = ctx.totalIterations != null ? `/${ctx.totalIterations}` : "";
            setStatus(
              label ??
                `Step ${ctx.iteration}${totalStr} (${SolverStatus[ctx.status] ?? ctx.status})`,
            );
            setTick((t) => t + 1);
          },
          { frameBudgetMs: 10, signal: ac.signal },
        );
        if (!ac.signal.aborted && finalCtx) {
          finalizeRun(st);
        }
      } catch (err) {
        if (err?.name !== "AbortError") {
          setIsRunning(false);
          setStatus(`Error: ${err.message}`);
        }
      }
    },
    [finalizeRun, onAfterStep],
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
        const created = await setupFn(ac.signal);
        if (ac.signal.aborted) {
          created?.solver?.free?.();
          created?.layout?.free?.();
          created?.graph?.free?.();
          if (typeof created?.extra?.cleanup === "function") {
            created.extra.cleanup();
          } else if (typeof created?.extra?.free === "function") {
            created.extra.free();
          } else if (Array.isArray(created?.extra)) {
            created.extra.forEach((x) => x?.free?.());
          }
          return;
        }
        const st = stateRef.current;
        st.graph = created.graph;
        st.layout = created.layout;
        st.solver = created.solver;
        st.extra = created.extra ?? null;
        st.loaded = created.loaded ?? null;
        st.startTime = performance.now();
        st.initialElapsedMs = created.initialElapsedMs ?? null;
        sceneRef.current = created.scene;
        setTick((t) => t + 1);

        if (created.initialStatus) {
          setStatus(created.initialStatus);
        }
        if (created.immediate) {
          finalizeRun(st);
          return;
        }
        await launchLoop(st, ac);
      } catch (err) {
        if (err?.name !== "AbortError") {
          setStatus(`Error: ${err.message}`);
          setIsRunning(false);
        }
      }
    })();

    return () => {
      ac.abort();
      cleanup();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, restartNonce]);

  const pause = useCallback(() => {
    const st = stateRef.current;
    if (!st.ac) return;
    st.ac.abort();
    st.ac = null;
    setIsRunning(false);
  }, []);

  const resume = useCallback(() => {
    const st = stateRef.current;
    if (!st.solver || st.solver.isFinished || isRunning) return;
    const ac = new AbortController();
    st.ac = ac;
    launchLoop(st, ac);
  }, [isRunning, launchLoop]);

  const stepOnce = useCallback(() => {
    const st = stateRef.current;
    if (!st.solver || st.solver.isFinished || isRunning) return;
    try {
      const target = st.extra?.targetBuffer ?? st.layout;
      const nextStatus = st.solver.step(target);
      const ctx = {
        iteration: st.solver.iteration,
        totalIterations: st.solver.totalIterations,
        status: nextStatus,
        layout: target,
      };
      const label = onAfterStep
        ? onAfterStep({
            ctx,
            solver: st.solver,
            layout: st.layout,
            graph: st.graph,
            scene: sceneRef.current,
            extra: st.extra,
            loaded: st.loaded,
          })
        : null;
      if (!onAfterStep && sceneRef.current && st.layout) {
        sceneRef.current.coords = st.layout.coordsView();
      }
      const totalStr = ctx.totalIterations != null ? `/${ctx.totalIterations}` : "";
      setStatus(
        label ?? `Step ${ctx.iteration}${totalStr} (${SolverStatus[nextStatus] ?? nextStatus})`,
      );
      setTick((t) => t + 1);
      if (st.solver.isFinished) {
        finalizeRun(st);
      }
    } catch (err) {
      setStatus(`Error: ${err.message}`);
    }
  }, [finalizeRun, isRunning, onAfterStep]);

  const restart = useCallback(() => {
    setRestartNonce((n) => n + 1);
  }, []);

  return {
    sceneRef,
    tick,
    status,
    setStatus,
    metrics,
    elapsedMs,
    playback: {
      isRunning,
      isFinished,
      pause,
      resume,
      stepOnce,
      restart,
    },
  };
}
