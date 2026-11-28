const CATEGORY_LABELS = {
  small: "Small Classic",
  medium: "Medium Benchmark",
  large: "Large Benchmark",
  synthetic: "Synthetic Generators",
};

export function DemoControls({
  dataset,
  onDatasetChange,
  datasets = [],
  seed,
  onSeedChange,
  playback,
  children,
}) {
  const grouped = {};
  for (const item of datasets) {
    if (!grouped[item.category]) grouped[item.category] = [];
    grouped[item.category].push(item);
  }

  return (
    <div className="demo-controls box p-3 mb-3">
      <div className="demo-controls-row">
        {datasets.length > 0 && (
          <div className="control-group">
            <label className="label is-small mb-1" htmlFor="dataset-select">
              Dataset
            </label>
            <div className="select is-small">
              <select
                id="dataset-select"
                data-testid="dataset-select"
                value={dataset}
                onChange={(e) => onDatasetChange(e.target.value)}
              >
                {Object.entries(grouped).map(([cat, items]) => (
                  <optgroup key={cat} label={CATEGORY_LABELS[cat] ?? cat}>
                    {items.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.label}
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
            </div>
          </div>
        )}

        {children}

        {typeof seed === "number" && onSeedChange && (
          <div className="control-group">
            <label className="label is-small mb-1" htmlFor="seed-input">
              Seed
            </label>
            <input
              id="seed-input"
              className="input is-small"
              style={{ width: "76px" }}
              type="number"
              min="1"
              max="99999"
              value={seed}
              onChange={(e) => onSeedChange(Math.max(1, Number(e.target.value) || 1))}
            />
          </div>
        )}

        {playback && (
          <div className="control-group">
            <label className="label is-small mb-1">Playback</label>
            <div className="buttons has-addons mb-0">
              {playback.isRunning ? (
                <button
                  type="button"
                  data-testid="btn-pause"
                  className="button is-small is-warning"
                  onClick={playback.pause}
                >
                  Pause
                </button>
              ) : (
                <button
                  type="button"
                  data-testid="btn-play"
                  className="button is-small is-success"
                  disabled={playback.isFinished}
                  onClick={playback.resume}
                >
                  Play
                </button>
              )}
              <button
                type="button"
                data-testid="btn-step"
                className="button is-small is-info is-light"
                disabled={playback.isRunning || playback.isFinished}
                onClick={playback.stepOnce}
              >
                Step +1
              </button>
              <button
                type="button"
                data-testid="btn-restart"
                className="button is-small is-light"
                onClick={playback.restart}
              >
                Restart
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
