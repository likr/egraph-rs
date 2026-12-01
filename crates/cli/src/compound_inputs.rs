use std::fs;
use std::path::Path;

use egraph::core::{CoreError, Graph, IterativeSolver, Layout2d, LayoutGenerator};
use egraph::layout::{
    CompoundHierarchy, CompoundNodeBounds, CoseConfig, CoseSolver, FcoseConfig, FcoseConstraints,
    FcoseDraftGenerator, FcoseQuality, FcoseSolver,
};
use serde::Deserialize;

use crate::args::{FcoseQualityArg, LayoutArgs, LayoutMethod, ManifoldArg};
use crate::io::{CliError, CliResult};

/// Validated compound-graph hierarchy, node sizes, and `fCoSE` constraints for CLI execution.
pub struct ResolvedCompoundInputs {
    pub hierarchy: CompoundHierarchy,
    pub bounds: CompoundNodeBounds<f64>,
    pub constraints: FcoseConstraints<f64>,
}

impl ResolvedCompoundInputs {
    /// Constructs default flat hierarchy, uniform default extents, and empty constraints.
    pub fn flat_defaults(graph: &Graph<f64>) -> CliResult<Self> {
        let hierarchy = CompoundHierarchy::flat(graph);
        let bounds = CompoundNodeBounds::uniform(
            graph.num_nodes(),
            CompoundNodeBounds::<f64>::default_node_width(),
            CompoundNodeBounds::<f64>::default_node_height(),
        )?
        .with_padding(CompoundNodeBounds::<f64>::default_padding());
        Ok(Self {
            hierarchy,
            bounds,
            constraints: FcoseConstraints::new(),
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeSizesJson {
    widths: Vec<f64>,
    heights: Vec<f64>,
    #[serde(default)]
    padding: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FcoseConstraintsJson {
    #[serde(default)]
    fixed: Vec<(u32, f64, f64)>,
    #[serde(default)]
    horizontal_alignments: Vec<Vec<u32>>,
    #[serde(default)]
    vertical_alignments: Vec<Vec<u32>>,
    #[serde(default)]
    relative_horizontal: Vec<(u32, u32, f64)>,
    #[serde(default)]
    relative_vertical: Vec<(u32, u32, f64)>,
}

/// Validates CoSE/fCoSE-specific CLI flags fail-fast before graph I/O or solver execution.
pub fn validate_compound_layout_args(args: &LayoutArgs) -> CliResult<()> {
    let is_cose = args.method == LayoutMethod::Cose;
    let is_fcose_family = matches!(args.method, LayoutMethod::Fcose | LayoutMethod::FcoseDraft);
    let has_compound_inputs = args.parents_json.is_some()
        || args.compound_flags_json.is_some()
        || args.node_sizes_json.is_some();

    if has_compound_inputs && !is_cose && !is_fcose_family {
        return Err(CliError::InvalidInput(
            "--parents-json, --compound-flags-json, and --node-sizes-json require --method cose, fcose, or fcose-draft"
                .to_string(),
        ));
    }
    if args.fcose_constraints_json.is_some() && !is_fcose_family {
        return Err(CliError::InvalidInput(
            "--fcose-constraints-json requires --method fcose or fcose-draft".to_string(),
        ));
    }
    if args.fcose_quality.is_some() && !is_fcose_family {
        return Err(CliError::InvalidInput(
            "--fcose-quality requires --method fcose or fcose-draft".to_string(),
        ));
    }
    if args.method == LayoutMethod::FcoseDraft
        && matches!(
            args.fcose_quality,
            Some(FcoseQualityArg::Default | FcoseQualityArg::Proof)
        )
    {
        return Err(CliError::InvalidInput(
            "--method fcose-draft only supports --fcose-quality draft".to_string(),
        ));
    }
    if (has_compound_inputs
        || args.fcose_constraints_json.is_some()
        || args.fcose_quality.is_some())
        && (args.dims != 2 || args.manifold != ManifoldArg::None)
    {
        return Err(CliError::InvalidInput(
            "CoSE/fCoSE options require 2D Euclidean layout (--dims 2 --manifold none)".to_string(),
        ));
    }
    Ok(())
}

/// Loads `parents` (`null | u32`) from a JSON array file and validates length `== expected_nodes`.
pub fn load_parents_json(path: &Path, expected_nodes: usize) -> CliResult<Vec<Option<u32>>> {
    let content = fs::read_to_string(path)?;
    let val: serde_json::Value = serde_json::from_str(&content)?;
    let items = val.as_array().ok_or_else(|| {
        CliError::InvalidInput(format!(
            "expected a JSON array of null | int in '{}'",
            path.display()
        ))
    })?;
    if items.len() != expected_nodes {
        return Err(CliError::Core(CoreError::dimension_mismatch(
            expected_nodes,
            items.len(),
            "parents_json",
        )));
    }
    let mut parents = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        match item {
            serde_json::Value::Null => parents.push(None),
            serde_json::Value::Number(num) => {
                let raw = num.as_u64().ok_or_else(|| {
                    CliError::InvalidInput(format!(
                        "parent entry at index {idx} in '{}' must be null or a non-negative integer",
                        path.display()
                    ))
                })?;
                let p = u32::try_from(raw).map_err(|_| {
                    CliError::InvalidInput(format!(
                        "parent index {raw} at index {idx} in '{}' exceeds u32::MAX",
                        path.display()
                    ))
                })?;
                parents.push(Some(p));
            }
            _ => {
                return Err(CliError::InvalidInput(format!(
                    "parent entry at index {idx} in '{}' must be null or a non-negative integer",
                    path.display()
                )));
            }
        }
    }
    Ok(parents)
}

/// Loads `is_compound` boolean flags from a JSON array file and validates length `== expected_nodes`.
pub fn load_compound_flags_json(path: &Path, expected_nodes: usize) -> CliResult<Vec<bool>> {
    let content = fs::read_to_string(path)?;
    let val: serde_json::Value = serde_json::from_str(&content)?;
    let items = val.as_array().ok_or_else(|| {
        CliError::InvalidInput(format!(
            "expected a JSON array of bool in '{}'",
            path.display()
        ))
    })?;
    if items.len() != expected_nodes {
        return Err(CliError::Core(CoreError::dimension_mismatch(
            expected_nodes,
            items.len(),
            "compound_flags_json",
        )));
    }
    let mut flags = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let b = item.as_bool().ok_or_else(|| {
            CliError::InvalidInput(format!(
                "compound flag at index {idx} in '{}' must be a JSON boolean",
                path.display()
            ))
        })?;
        flags.push(b);
    }
    Ok(flags)
}

/// Loads per-node `{ "widths": [...], "heights": [...] }` bounds from a JSON file and validates
/// dimensions and finite non-negativity.
pub fn load_node_sizes_json(
    path: &Path,
    expected_nodes: usize,
) -> CliResult<CompoundNodeBounds<f64>> {
    let content = fs::read_to_string(path)?;
    let parsed: NodeSizesJson = serde_json::from_str(&content)?;
    if parsed.widths.len() != expected_nodes {
        return Err(CliError::Core(CoreError::dimension_mismatch(
            expected_nodes,
            parsed.widths.len(),
            "node_sizes_json::widths",
        )));
    }
    if parsed.heights.len() != expected_nodes {
        return Err(CliError::Core(CoreError::dimension_mismatch(
            expected_nodes,
            parsed.heights.len(),
            "node_sizes_json::heights",
        )));
    }
    let mut bounds = CompoundNodeBounds::from_dimensions(&parsed.widths, &parsed.heights)?;
    if let Some(padding) = parsed.padding {
        bounds.set_padding(padding)?;
    }
    bounds.validate()?;
    Ok(bounds)
}

/// Loads and validates `fCoSE` constraints (`fixed`, `horizontal_alignments`,
/// `vertical_alignments`, `relative_horizontal`, `relative_vertical`) from a JSON file.
pub fn load_fcose_constraints_json(
    path: &Path,
    hierarchy: &CompoundHierarchy,
) -> CliResult<FcoseConstraints<f64>> {
    let content = fs::read_to_string(path)?;
    let parsed: FcoseConstraintsJson = serde_json::from_str(&content)?;
    let constraints = FcoseConstraints::new()
        .with_fixed(&parsed.fixed)
        .with_horizontal_alignments(&parsed.horizontal_alignments)
        .with_vertical_alignments(&parsed.vertical_alignments)
        .with_relative_horizontal(&parsed.relative_horizontal)
        .with_relative_vertical(&parsed.relative_vertical);
    constraints.validate(hierarchy)?;
    Ok(constraints)
}

/// Resolves and validates optional compound hierarchy, node size, and constraint JSON inputs.
pub fn resolve_compound_inputs(
    graph: &Graph<f64>,
    parents_json: Option<&Path>,
    compound_flags_json: Option<&Path>,
    node_sizes_json: Option<&Path>,
    fcose_constraints_json: Option<&Path>,
) -> CliResult<ResolvedCompoundInputs> {
    let n = graph.num_nodes();
    let parents = parents_json.map(|p| load_parents_json(p, n)).transpose()?;
    let flags = compound_flags_json
        .map(|p| load_compound_flags_json(p, n))
        .transpose()?;

    let hierarchy = match (parents.as_deref(), flags.as_deref()) {
        (Some(p), Some(f)) => CompoundHierarchy::with_compound_flags(graph, p, f)?,
        (None, Some(f)) => {
            let root_parents = vec![None; n];
            CompoundHierarchy::with_compound_flags(graph, &root_parents, f)?
        }
        (Some(p), None) => CompoundHierarchy::new(graph, p)?,
        (None, None) => CompoundHierarchy::flat(graph),
    };

    let bounds = match node_sizes_json {
        Some(p) => load_node_sizes_json(p, n)?,
        None => CompoundNodeBounds::uniform(
            n,
            CompoundNodeBounds::<f64>::default_node_width(),
            CompoundNodeBounds::<f64>::default_node_height(),
        )?
        .with_padding(CompoundNodeBounds::<f64>::default_padding()),
    };

    let constraints = match fcose_constraints_json {
        Some(p) => load_fcose_constraints_json(p, &hierarchy)?,
        None => FcoseConstraints::new(),
    };

    Ok(ResolvedCompoundInputs {
        hierarchy,
        bounds,
        constraints,
    })
}

/// Executes `cose`, `fcose`, or `fcose-draft` on `layout` using validated compound inputs.
pub fn run_compound_layout_method(
    graph: &Graph<f64>,
    layout: &mut Layout2d<f64>,
    method: LayoutMethod,
    fcose_quality: Option<FcoseQualityArg>,
    inputs: ResolvedCompoundInputs,
    seed: u64,
) -> CliResult<()> {
    match method {
        LayoutMethod::Cose => {
            let cfg = CoseConfig::new().with_seed(seed);
            let mut solver = CoseSolver::new(graph, inputs.hierarchy, inputs.bounds, cfg)?;
            solver.run(layout)?;
        }
        LayoutMethod::FcoseDraft => {
            let cfg = FcoseConfig::from_quality(FcoseQuality::Default).with_seed(seed);
            let mut generator = FcoseDraftGenerator::new(
                graph,
                inputs.hierarchy,
                inputs.bounds,
                inputs.constraints,
                cfg,
            )?;
            *layout = generator.generate()?;
        }
        LayoutMethod::Fcose => match fcose_quality.unwrap_or(FcoseQualityArg::Default) {
            FcoseQualityArg::Draft => {
                let cfg = FcoseConfig::from_quality(FcoseQuality::Default).with_seed(seed);
                let mut generator = FcoseDraftGenerator::new(
                    graph,
                    inputs.hierarchy,
                    inputs.bounds,
                    inputs.constraints,
                    cfg,
                )?;
                *layout = generator.generate()?;
            }
            FcoseQualityArg::Default => {
                let cfg = FcoseConfig::from_quality(FcoseQuality::Default).with_seed(seed);
                let mut solver = FcoseSolver::new(
                    graph,
                    inputs.hierarchy,
                    inputs.bounds,
                    inputs.constraints,
                    cfg,
                )?;
                solver.run(layout)?;
            }
            FcoseQualityArg::Proof => {
                let cfg = FcoseConfig::from_quality(FcoseQuality::Proof).with_seed(seed);
                let mut solver = FcoseSolver::new(
                    graph,
                    inputs.hierarchy,
                    inputs.bounds,
                    inputs.constraints,
                    cfg,
                )?;
                solver.run(layout)?;
            }
        },
        other => {
            return Err(CliError::InvalidInput(format!(
                "method {:?} is not a CoSE/fCoSE compound layout method",
                other
            )));
        }
    }
    Ok(())
}
