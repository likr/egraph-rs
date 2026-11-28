import { useCallback, useEffect, useRef, useState } from "react";

export function drawGraph3dToCanvas(canvas, scene, view) {
  if (!canvas || !scene || !scene.coords || scene.numNodes === 0) {
    return;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return;
  }

  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 800;
  const height = canvas.clientHeight || 560;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const { coords, numNodes, links = [], nodes = [], nodeRadius = 4.5 } = scene;
  let cx = 0;
  let cy = 0;
  let cz = 0;
  let valid = 0;
  for (let i = 0; i < numNodes; i++) {
    const x = coords[3 * i];
    const y = coords[3 * i + 1];
    const z = coords[3 * i + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    cx += x;
    cy += y;
    cz += z;
    valid += 1;
  }
  if (valid === 0) {
    ctx.restore();
    return;
  }
  cx /= valid;
  cy /= valid;
  cz /= valid;

  let maxR = 1e-4;
  for (let i = 0; i < numNodes; i++) {
    const dx = coords[3 * i] - cx;
    const dy = coords[3 * i + 1] - cy;
    const dz = coords[3 * i + 2] - cz;
    const r = Math.hypot(dx, dy, dz);
    if (Number.isFinite(r) && r > maxR) maxR = r;
  }

  const cosY = Math.cos(view.yaw);
  const sinY = Math.sin(view.yaw);
  const cosP = Math.cos(view.pitch);
  const sinP = Math.sin(view.pitch);
  const fov = 3.2;
  const scale = Math.min(width, height) * 0.42 * view.zoom;

  const px = new Float32Array(numNodes);
  const py = new Float32Array(numNodes);
  const pz = new Float32Array(numNodes);
  const persp = new Float32Array(numNodes);

  for (let i = 0; i < numNodes; i++) {
    const nx = (coords[3 * i] - cx) / maxR;
    const ny = (coords[3 * i + 1] - cy) / maxR;
    const nz = (coords[3 * i + 2] - cz) / maxR;

    const rx = nx * cosY + nz * sinY;
    const rz1 = -nx * sinY + nz * cosY;
    const ry = ny * cosP - rz1 * sinP;
    const rz = ny * sinP + rz1 * cosP;

    const k = fov / Math.max(0.35, fov - rz);
    px[i] = width * 0.5 + rx * k * scale;
    py[i] = height * 0.5 + ry * k * scale;
    pz[i] = rz;
    persp[i] = k;
  }

  ctx.lineWidth = numNodes > 300 ? 0.65 : 1.05;
  ctx.strokeStyle = "rgba(110, 125, 145, 0.28)";
  ctx.beginPath();
  for (let i = 0; i < links.length; i++) {
    const { source, target } = links[i];
    ctx.moveTo(px[source], py[source]);
    ctx.lineTo(px[target], py[target]);
  }
  ctx.stroke();

  const order = Array.from({ length: numNodes }, (_, i) => i);
  order.sort((a, b) => pz[a] - pz[b]);

  const baseR = numNodes > 300 ? Math.min(nodeRadius, 2.8) : nodeRadius;
  for (let k = 0; k < order.length; k++) {
    const i = order[k];
    const depthAlpha = Math.max(0.35, Math.min(1.0, 0.68 + pz[i] * 0.32));
    const r = Math.max(1.5, baseR * persp[i]);
    ctx.globalAlpha = depthAlpha;
    ctx.beginPath();
    ctx.arc(px[i], py[i], r, 0, Math.PI * 2);
    ctx.fillStyle = nodes[i]?.color ?? "#3273dc";
    ctx.fill();
    if (numNodes <= 250) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 0.9;
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1.0;
  ctx.restore();
}

export function GraphCanvas3d({ sceneRef, tick }) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const viewRef = useRef({ yaw: 0.45, pitch: 0.3, zoom: 1.0 });
  const dragRef = useRef(null);
  const [autoRotate, setAutoRotate] = useState(true);

  const redraw = useCallback(() => {
    drawGraph3dToCanvas(canvasRef.current, sceneRef.current, viewRef.current);
  }, [sceneRef]);

  useEffect(() => {
    redraw();
  }, [tick, redraw]);

  useEffect(() => {
    if (!autoRotate) return undefined;
    let rafId = null;
    const spin = () => {
      if (!dragRef.current) {
        viewRef.current.yaw += 0.006;
        redraw();
      }
      rafId = window.requestAnimationFrame(spin);
    };
    rafId = window.requestAnimationFrame(spin);
    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, [autoRotate, redraw]);

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap || typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", redraw);
      return () => window.removeEventListener("resize", redraw);
    }
    const ro = new ResizeObserver(() => redraw());
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [redraw]);

  const handlePointerDown = (event) => {
    dragRef.current = { x: event.clientX, y: event.clientY };
    event.currentTarget.setPointerCapture?.(event.pointerId);
  };

  const handlePointerMove = (event) => {
    if (!dragRef.current) return;
    const dx = event.clientX - dragRef.current.x;
    const dy = event.clientY - dragRef.current.y;
    dragRef.current = { x: event.clientX, y: event.clientY };
    viewRef.current.yaw += dx * 0.008;
    viewRef.current.pitch = Math.max(-1.45, Math.min(1.45, viewRef.current.pitch + dy * 0.008));
    redraw();
  };

  const handlePointerUp = () => {
    dragRef.current = null;
  };

  const handleWheel = (event) => {
    event.preventDefault();
    const factor = event.deltaY < 0 ? 1.1 : 0.9;
    viewRef.current.zoom = Math.max(0.3, Math.min(5.0, viewRef.current.zoom * factor));
    redraw();
  };

  const handleReset = () => {
    viewRef.current = { yaw: 0.45, pitch: 0.3, zoom: 1.0 };
    redraw();
  };

  return (
    <div ref={wrapRef} className="graph-canvas-wrap">
      <canvas
        ref={canvasRef}
        data-testid="graph-canvas-3d"
        style={{ cursor: "grab" }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onWheel={handleWheel}
      />
      <div className="canvas-overlay-controls">
        <button
          type="button"
          className={`button is-small ${autoRotate ? "is-info" : "is-light"}`}
          onClick={() => setAutoRotate((v) => !v)}
        >
          {autoRotate ? "Auto-Rotate: On" : "Auto-Rotate: Off"}
        </button>
        <button type="button" className="button is-small is-light" onClick={handleReset}>
          Reset View
        </button>
      </div>
    </div>
  );
}
