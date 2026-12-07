import { TargetKind, TsNetBackend, TsNetSolver, tsnetLinearLr } from "egraph";
import { CITATIONS } from "../citations";
import { Layout3dPage } from "../components/Layout3dPage";

const createSolver = ({ graph, numNodes, seed }) => {
  const effK = Math.min(20, Math.max(2, numNodes - 1));
  return TsNetSolver.fromGraphPartialBfs(graph, {
    target: TargetKind.Layout3d,
    backend: TsNetBackend.BarnesHut,
    k: effK,
    uniformPerplexity: Math.min(8, Math.max(1.5, (numNodes - 1) * 0.5)),
    stageIterations: [100, 60, 120],
    learningRate: tsnetLinearLr(numNodes),
    seed,
  });
};

export function ExampleTsNet3d() {
  return (
    <Layout3dPage
      title="tsNET (3D Barnes–Hut)"
      citation={CITATIONS.tsnet.full}
      createSolver={createSolver}
    />
  );
}
