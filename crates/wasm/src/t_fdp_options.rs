//! Option, backend, and $k$-NN extraction helpers for `TFdpSolver`.

use egraph::layout::{
    TFdpConfig,
    neighbor::{
        BarnesHut as NeighborBarnesHut, Exact as NeighborExact, IbFft, TFdpBackend2d, TFdpBackend3d,
    },
};
use egraph::neighborhood::KnnGraph;
use egraph::spatial::IbFftConfig;
use wasm_bindgen::{JsCast, prelude::*};

use crate::enums::{FieldRepulsionBackend, InterpolationOrder as JsInterpolationOrder, TargetKind};
use crate::js_convert::{
    core_err_to_js, invalid_input_err, parse_f64_sequence, parse_non_negative_usize,
    parse_u32_sequence, unsupported_err,
};
use crate::js_options::{
    check_options_arg, get_prop, opt_enum_prop, opt_f64_prop, opt_seed_prop_with_default,
    opt_target_kind, opt_usize_prop,
};

pub(crate) fn parse_ibfft_from_options(options: &JsValue) -> Result<IbFftConfig, JsValue> {
    let mut cfg = IbFftConfig::default();
    if let Some(ord) =
        opt_enum_prop::<JsInterpolationOrder>(options, "interpolationOrder", "ibfft")?
    {
        cfg.order = ord.into();
    }
    let gp_val = get_prop(options, "gridPolicy")?;
    if !gp_val.is_undefined() && !gp_val.is_null() {
        cfg.grid_policy = crate::pluggable_policies::parse_ibfft_grid_policy(&gp_val)?;
    } else {
        let intervals = opt_usize_prop(options, "intervals", 25)?;
        let min_dim = opt_usize_prop(options, "minGridDim", 64)?;
        let max_dim = opt_usize_prop(options, "maxGridDim", 512)?;
        cfg = cfg.with_span_scaled_grid(intervals, min_dim, max_dim);
    }
    let sp_val = get_prop(options, "softeningPolicy")?;
    if !sp_val.is_undefined() && !sp_val.is_null() {
        cfg.softening_policy = crate::pluggable_policies::parse_kernel_softening_policy(&sp_val)?;
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(cfg)
}

pub(crate) fn parse_t_fdp_config_with_ctx(
    options: &JsValue,
    ctx: &str,
) -> Result<TFdpConfig, JsValue> {
    let mut cfg = TFdpConfig::default();
    if check_options_arg(options, ctx)? {
        cfg.iterations = opt_usize_prop(options, "iterations", cfg.iterations)?;
        cfg.learning_rate = opt_f64_prop(options, "learningRate", cfg.learning_rate)?;
        cfg.momentum = opt_f64_prop(options, "momentum", cfg.momentum)?;
        cfg.alpha = opt_f64_prop(options, "alpha", cfg.alpha)?;
        cfg.gamma = opt_f64_prop(options, "gamma", cfg.gamma)?;
        cfg.rho.start_weight = opt_f64_prop(options, "rhoStart", cfg.rho.start_weight)?;
        cfg.rho.end_weight = opt_f64_prop(options, "rhoEnd", cfg.rho.end_weight)?;
        cfg.rho.power = opt_f64_prop(options, "rhoPower", cfg.rho.power)?;
        cfg.seed = opt_seed_prop_with_default(options, cfg.seed)?;
    }
    cfg.validate().map_err(core_err_to_js)?;
    Ok(cfg)
}

pub(crate) enum TFdpBackendChoice {
    Dim2(TFdpBackend2d),
    Dim3(TFdpBackend3d),
    DimN(NeighborExact),
}

pub(crate) fn parse_t_fdp_target_backend(
    options: &JsValue,
) -> Result<(TargetKind, TFdpBackendChoice), JsValue> {
    let has_opts = check_options_arg(options, "TFdpSolver")?;
    let target = if has_opts {
        opt_target_kind(options, "TFdpSolver")?
    } else {
        TargetKind::Layout2d
    };
    let backend_opt = if has_opts {
        opt_enum_prop::<FieldRepulsionBackend>(options, "backend", "TFdpSolver")?
    } else {
        None
    };

    let mut bh_cfg = NeighborBarnesHut::default();
    let mut exact_cfg = NeighborExact::default();
    let ibfft_cfg = if has_opts {
        bh_cfg.theta = opt_f64_prop(options, "theta", bh_cfg.theta)?;
        bh_cfg.quadtree_max_depth =
            opt_usize_prop(options, "quadtreeMaxDepth", bh_cfg.quadtree_max_depth)?;
        bh_cfg.coincident_dist_sq =
            opt_f64_prop(options, "coincidentDistSq", bh_cfg.coincident_dist_sq)?;
        exact_cfg.min_total_z = opt_f64_prop(options, "minTotalZ", exact_cfg.min_total_z)?;
        exact_cfg.entropy_min_dist =
            opt_f64_prop(options, "entropyMinDist", exact_cfg.entropy_min_dist)?;
        parse_ibfft_from_options(options)?
    } else {
        IbFftConfig::default()
    };
    bh_cfg.validate().map_err(core_err_to_js)?;
    exact_cfg.validate().map_err(core_err_to_js)?;

    let choice = match (target, backend_opt) {
        (TargetKind::Manifold2d, _) => {
            return Err(unsupported_err(
                "TFdpSolver does not support target Manifold2d",
            ));
        }
        (
            TargetKind::Layout2d,
            None | Some(FieldRepulsionBackend::Auto | FieldRepulsionBackend::IbFft),
        ) => TFdpBackendChoice::Dim2(TFdpBackend2d::IbFft(IbFft::new().with_ibfft(ibfft_cfg))),
        (TargetKind::Layout2d, Some(FieldRepulsionBackend::BarnesHut)) => {
            TFdpBackendChoice::Dim2(TFdpBackend2d::BarnesHut(bh_cfg))
        }
        (TargetKind::Layout2d, Some(FieldRepulsionBackend::Exact)) => {
            TFdpBackendChoice::Dim2(TFdpBackend2d::Exact(exact_cfg))
        }
        (
            TargetKind::Layout3d,
            None | Some(FieldRepulsionBackend::Auto | FieldRepulsionBackend::BarnesHut),
        ) => TFdpBackendChoice::Dim3(TFdpBackend3d::BarnesHut(bh_cfg)),
        (TargetKind::Layout3d, Some(FieldRepulsionBackend::Exact)) => {
            TFdpBackendChoice::Dim3(TFdpBackend3d::Exact(exact_cfg))
        }
        (TargetKind::Layout3d, Some(FieldRepulsionBackend::IbFft)) => {
            return Err(unsupported_err(
                "TFdpSolver target Layout3d does not support 2D FFT backend FieldRepulsionBackend.IbFft",
            ));
        }
        (
            TargetKind::LayoutNd,
            None | Some(FieldRepulsionBackend::Auto | FieldRepulsionBackend::Exact),
        ) => TFdpBackendChoice::DimN(exact_cfg),
        (TargetKind::LayoutNd, Some(b)) => {
            return Err(unsupported_err(format!(
                "TFdpSolver target LayoutNd only supports FieldRepulsionBackend.Exact, got {b:?}"
            )));
        }
    };
    Ok((target, choice))
}

pub(crate) fn try_extract_knn_graph(val: &JsValue) -> Result<Option<KnnGraph>, JsValue> {
    if val.is_null()
        || val.is_undefined()
        || !val.is_object()
        || js_sys::Array::is_array(val)
        || js_sys::ArrayBuffer::is_view(val)
        || val.is_function()
    {
        return Ok(None);
    }
    let num_nodes_val = get_prop(val, "numNodes")?;
    let indptr_prop = get_prop(val, "indptr")?;
    let indices_prop = get_prop(val, "indices")?;
    let distances_prop = get_prop(val, "distances")?;
    let (Some(num_nodes_f), Some(indptr_fn), Some(indices_fn), Some(distances_fn)) = (
        num_nodes_val.as_f64(),
        indptr_prop.dyn_ref::<js_sys::Function>(),
        indices_prop.dyn_ref::<js_sys::Function>(),
        distances_prop.dyn_ref::<js_sys::Function>(),
    ) else {
        return Ok(None);
    };
    let n = parse_non_negative_usize(num_nodes_f, "knn.numNodes")?;
    let raw_indptr = indptr_fn.call0(val).map_err(|err| {
        invalid_input_err(format!("TFdpSolver.fromKnn: knn.indptr() failed: {err:?}"))
    })?;
    let raw_indices = indices_fn.call0(val).map_err(|err| {
        invalid_input_err(format!("TFdpSolver.fromKnn: knn.indices() failed: {err:?}"))
    })?;
    let raw_distances = distances_fn.call0(val).map_err(|err| {
        invalid_input_err(format!(
            "TFdpSolver.fromKnn: knn.distances() failed: {err:?}"
        ))
    })?;
    let indptr = parse_u32_sequence(&raw_indptr, "knn.indptr")?;
    let indices = parse_u32_sequence(&raw_indices, "knn.indices")?;
    let distances = parse_f64_sequence(&raw_distances, "knn.distances")?;
    let knn = KnnGraph::new_validated(n, indptr, indices, distances).map_err(core_err_to_js)?;
    Ok(Some(knn))
}
