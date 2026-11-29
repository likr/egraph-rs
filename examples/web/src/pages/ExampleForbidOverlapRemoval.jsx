import { useCallback, useState } from "react";
import { ForbidOverlapRemoval, ForbidVariant } from "egraph";
import { CITATIONS } from "../citations";
import { OverlapRemovalPage } from "../components/OverlapRemovalPage";

const FORBID_VARIANTS = [
  { value: ForbidVariant.SparseForbid, label: "SparseForbid" },
  { value: ForbidVariant.Forbid, label: "Forbid" },
  { value: ForbidVariant.ForbidPrime, label: "ForbidPrime" },
];

export function ExampleForbidOverlapRemoval() {
  const [variant, setVariant] = useState(ForbidVariant.SparseForbid);

  const createSolver = useCallback(
    ({ radii, padding, seed }) =>
      ForbidOverlapRemoval.fromRadii(radii, {
        variant,
        padding,
        seed,
      }),
    [variant],
  );

  return (
    <OverlapRemovalPage
      title="FORBID Overlap Removal"
      shortName="FORBID"
      citation={CITATIONS.forbid.full}
      createSolver={createSolver}
      extraDeps={[variant]}
      extraControls={
        <div className="control-group">
          <label className="label is-small mb-1" htmlFor="forbid-variant">
            Variant
          </label>
          <div className="select is-small">
            <select
              id="forbid-variant"
              value={variant}
              onChange={(e) => setVariant(Number(e.target.value))}
            >
              {FORBID_VARIANTS.map((v) => (
                <option key={v.value} value={v.value}>
                  {v.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      }
    />
  );
}
