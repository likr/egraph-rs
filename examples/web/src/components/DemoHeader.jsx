import { Link } from "react-router-dom";
import { formatNumber } from "../graphUtils";

export function MetricsBadge({ metrics, elapsedMs }) {
  if (!metrics && elapsedMs == null) return null;
  return (
    <div className="metrics-bar">
      {elapsedMs != null && (
        <span className="tag is-light is-small">
          Time: <strong>&nbsp;{elapsedMs.toFixed(1)} ms</strong>
        </span>
      )}
      {metrics?.np1 != null && (
        <span className="tag is-info is-light is-small">
          NP1: <strong>&nbsp;{formatNumber(metrics.np1)}</strong>
        </span>
      )}
      {metrics?.np2 != null && (
        <span className="tag is-info is-light is-small">
          NP2: <strong>&nbsp;{formatNumber(metrics.np2)}</strong>
        </span>
      )}
      {metrics?.sns != null && (
        <span className="tag is-success is-light is-small">
          SNS: <strong>&nbsp;{formatNumber(metrics.sns)}</strong>
        </span>
      )}
      {metrics?.crosslessness != null && (
        <span className="tag is-warning is-light is-small">
          Crosslessness: <strong>&nbsp;{formatNumber(metrics.crosslessness)}</strong>
        </span>
      )}
      {metrics?.geodesicDistortion != null && (
        <span className="tag is-success is-light is-small">
          Geodesic Distortion: <strong>&nbsp;{formatNumber(metrics.geodesicDistortion)}</strong>
        </span>
      )}
      {metrics?.crossings != null && (
        <span className="tag is-warning is-light is-small">
          Crossings: <strong>&nbsp;{metrics.crossings}</strong>
        </span>
      )}
      {metrics?.extra &&
        Object.entries(metrics.extra).map(([key, val]) => (
          <span key={key} className="tag is-light is-small">
            {key}: <strong>&nbsp;{val}</strong>
          </span>
        ))}
    </div>
  );
}

export function DemoHeader({ title, citation, hint, targetTag, status, metrics, elapsedMs }) {
  return (
    <div className="demo-header mb-3">
      <div className="demo-header-top mb-1">
        <div className="is-flex is-flex-wrap-wrap is-align-items-center" style={{ gap: "0.5rem" }}>
          <Link to="/" className="button is-small is-light">
            ← All Demos
          </Link>
          <h1 className="title is-5 mb-0">{title}</h1>
          {targetTag && <span className="tag is-primary is-light is-small">{targetTag}</span>}
          {hint && <span className="tag is-warning is-light is-small">{hint}</span>}
        </div>
      </div>
      {citation && <p className="demo-citation is-size-7 has-text-grey mb-2">{citation}</p>}
      <div className="graph-status-bar">
        <span className="tag is-light">{status}</span>
        <MetricsBadge metrics={metrics} elapsedMs={elapsedMs} />
      </div>
    </div>
  );
}
