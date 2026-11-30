//! Helper parsers and execution dispatch for `RdMds.fromEigenpairs` and `RdMds.generate`.

use egraph::core::{CoreError, Graph, Layout2d, Layout3d, LayoutGenerator, LayoutNd};
use egraph::linalg::{RdMds, RdMdsConfig};
use wasm_bindgen::prelude::*;

use crate::enums::TargetKind;
use crate::js_convert::{
    core_err_to_js, invalid_input_err, non_finite_err, parse_f64_sequence, unsupported_err,
};
use crate::js_options::{
    check_options_arg, get_prop, is_plain_js_object, opt_bool_prop, opt_f64_prop,
    opt_maybe_usize_prop, opt_seed_prop_with_default, opt_target_kind,
};
use crate::layout_buffers::{JsLayout2d, JsLayoutNd};
use crate::layout3d::JsLayout3d;
use crate::linalg_mds::parse_optional_target_std;

#[derive(Debug, Clone)]
pub(crate) struct RdMdsEigenpairsSource {
    pub(crate) lambdas: Vec<f64>,
    pub(crate) vectors_nm: Vec<f64>,
    pub(crate) inv_sqrt_deg: Vec<f64>,
    pub(crate) num_nodes: usize,
    pub(crate) num_modes: usize,
}

fn parse_eigen_f64_sequence(val: &JsValue, name: &str) -> Result<Vec<f64>, JsValue> {
    if val.is_instance_of::<js_sys::Set>() || val.is_instance_of::<js_sys::Map>() {
        return Err(invalid_input_err(format!(
            "{name} must be a Float64Array, Float32Array, or numeric array"
        )));
    }
    let vals = parse_f64_sequence(val, name)?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(non_finite_err(format!("RdMds.fromEigenpairs::{name}")));
    }
    Ok(vals)
}

fn resolve_eigenpairs_dims(
    target: TargetKind,
    dims: Option<usize>,
) -> Result<Option<usize>, JsValue> {
    if dims == Some(0) {
        return Err(invalid_input_err("RdMds dims must be >= 1"));
    }
    match target {
        TargetKind::Layout2d => {
            if let Some(d) = dims
                && d != 2
            {
                return Err(core_err_to_js(CoreError::dimension_mismatch(
                    2,
                    d,
                    "RdMds.fromEigenpairs::dims",
                )));
            }
            Ok(Some(2))
        }
        TargetKind::Layout3d => {
            if let Some(d) = dims
                && d != 3
            {
                return Err(core_err_to_js(CoreError::dimension_mismatch(
                    3,
                    d,
                    "RdMds.fromEigenpairs::dims",
                )));
            }
            Ok(Some(3))
        }
        TargetKind::LayoutNd => Ok(Some(dims.unwrap_or(2))),
        TargetKind::Manifold2d => Err(unsupported_err(
            "RdMds only supports Euclidean targets (Layout2d, Layout3d, LayoutNd), not Manifold2d",
        )),
    }
}

pub(crate) fn parse_rd_mds_from_eigenpairs(
    lambdas: &JsValue,
    vectors: &JsValue,
    inv_sqrt_deg_or_options: &JsValue,
    options: &JsValue,
) -> Result<(TargetKind, RdMdsConfig, RdMdsEigenpairsSource), JsValue> {
    let (inv_val_opt, opts_val) = if is_plain_js_object(inv_sqrt_deg_or_options) {
        if !options.is_undefined() && !options.is_null() {
            return Err(invalid_input_err(
                "RdMds.fromEigenpairs: unexpected trailing argument after options object",
            ));
        }
        (None, inv_sqrt_deg_or_options)
    } else if inv_sqrt_deg_or_options.is_undefined() || inv_sqrt_deg_or_options.is_null() {
        (None, options)
    } else {
        (Some(inv_sqrt_deg_or_options), options)
    };

    let mut target = TargetKind::Layout2d;
    let mut config = RdMdsConfig::default();
    let mut num_nodes_opt: Option<usize> = None;
    let mut raw_dims: Option<usize> = None;

    if check_options_arg(opts_val, "RdMds.fromEigenpairs")? {
        target = opt_target_kind(opts_val, "MdsGenerator")?;
        raw_dims = opt_maybe_usize_prop(opts_val, "dims")?;
        config.eig_eps = opt_f64_prop(opts_val, "eigEps", config.eig_eps)?;
        config.degree_normalize =
            opt_bool_prop(opts_val, "degreeNormalize", config.degree_normalize)?;
        config.seed = opt_seed_prop_with_default(opts_val, config.seed)?;
        let ts_val = get_prop(opts_val, "targetStd")?;
        if !ts_val.is_undefined() {
            config.target_std = parse_optional_target_std(&ts_val)?;
        }
        num_nodes_opt = opt_maybe_usize_prop(opts_val, "numNodes")?;
    }

    config.dims = resolve_eigenpairs_dims(target, raw_dims)?;
    if !config.eig_eps.is_finite() {
        return Err(non_finite_err("RdMds.fromEigenpairs::eigEps"));
    }
    if config.eig_eps < 0.0 {
        return Err(invalid_input_err(
            "RdMds.fromEigenpairs: eigEps must be >= 0",
        ));
    }
    if let Some(t_std) = config.target_std {
        if !t_std.is_finite() || !(t_std as f32).is_finite() {
            return Err(non_finite_err("RdMds.fromEigenpairs::targetStd"));
        }
        if t_std <= 0.0 {
            return Err(invalid_input_err(
                "RdMds.fromEigenpairs: targetStd must be strictly positive",
            ));
        }
    }

    let lambdas_vec = parse_eigen_f64_sequence(lambdas, "lambdas")?;
    let vectors_nm = parse_eigen_f64_sequence(vectors, "vectors")?;
    let inv_opt = match inv_val_opt {
        Some(v) => Some(parse_eigen_f64_sequence(v, "invSqrtDeg")?),
        None => None,
    };

    let num_modes = lambdas_vec.len();
    if let (Some(inv), Some(n_opt)) = (inv_opt.as_ref(), num_nodes_opt)
        && inv.len() != n_opt
    {
        return Err(core_err_to_js(CoreError::dimension_mismatch(
            n_opt,
            inv.len(),
            "RdMds.fromEigenpairs::invSqrtDeg",
        )));
    }

    let num_nodes = if let Some(ref inv) = inv_opt {
        inv.len()
    } else if let Some(n_opt) = num_nodes_opt {
        n_opt
    } else if num_modes > 0 {
        if !vectors_nm.len().is_multiple_of(num_modes) {
            return Err(core_err_to_js(CoreError::dimension_mismatch(
                num_modes,
                vectors_nm.len(),
                "RdMds.fromEigenpairs::vectors",
            )));
        }
        vectors_nm.len() / num_modes
    } else {
        if !vectors_nm.is_empty() {
            return Err(core_err_to_js(CoreError::dimension_mismatch(
                0,
                vectors_nm.len(),
                "RdMds.fromEigenpairs::vectors",
            )));
        }
        0
    };

    let expected_vec_len = num_nodes
        .checked_mul(num_modes)
        .ok_or_else(|| invalid_input_err("RdMds.fromEigenpairs: vectors size overflow"))?;
    if vectors_nm.len() != expected_vec_len {
        return Err(core_err_to_js(CoreError::dimension_mismatch(
            expected_vec_len,
            vectors_nm.len(),
            "RdMds.fromEigenpairs::vectors",
        )));
    }

    let inv_sqrt_deg = match inv_opt {
        Some(inv) => inv,
        None => {
            if config.degree_normalize {
                return Err(invalid_input_err(
                    "invSqrtDeg is required when degreeNormalize=true",
                ));
            }
            vec![1.0; num_nodes]
        }
    };

    Ok((
        target,
        config,
        RdMdsEigenpairsSource {
            lambdas: lambdas_vec,
            vectors_nm,
            inv_sqrt_deg,
            num_nodes,
            num_modes,
        },
    ))
}

pub(crate) fn run_rd_mds_graph(
    target: TargetKind,
    graph: &Graph<f32>,
    config: RdMdsConfig,
) -> Result<JsValue, JsValue> {
    match target {
        TargetKind::Layout2d => {
            let l = RdMds::<Layout2d<f32>, f32>::from_config(graph, config)
                .generate()
                .map_err(core_err_to_js)?;
            Ok(JsLayout2d::from_layout2d(&l).into())
        }
        TargetKind::Layout3d => {
            let l = RdMds::<Layout3d<f32>, f32>::from_config(graph, config)
                .generate()
                .map_err(core_err_to_js)?;
            Ok(JsLayout3d::from_layout3d(&l).into())
        }
        TargetKind::LayoutNd => {
            let l = RdMds::<LayoutNd<f32>, f32>::from_config(graph, config)
                .generate()
                .map_err(core_err_to_js)?;
            Ok(JsLayoutNd::from_inner(l).into())
        }
        TargetKind::Manifold2d => unreachable!(),
    }
}

pub(crate) fn run_rd_mds_eigenpairs(
    target: TargetKind,
    src: &RdMdsEigenpairsSource,
    config: RdMdsConfig,
) -> Result<JsValue, JsValue> {
    match target {
        TargetKind::Layout2d => {
            let l = RdMds::<Layout2d<f32>, f64>::from_eigenpairs(
                &src.lambdas,
                &src.vectors_nm,
                &src.inv_sqrt_deg,
                src.num_nodes,
                src.num_modes,
            )
            .with_config(config)
            .generate()
            .map_err(core_err_to_js)?;
            Ok(JsLayout2d::from_layout2d(&l).into())
        }
        TargetKind::Layout3d => {
            let l = RdMds::<Layout3d<f32>, f64>::from_eigenpairs(
                &src.lambdas,
                &src.vectors_nm,
                &src.inv_sqrt_deg,
                src.num_nodes,
                src.num_modes,
            )
            .with_config(config)
            .generate()
            .map_err(core_err_to_js)?;
            Ok(JsLayout3d::from_layout3d(&l).into())
        }
        TargetKind::LayoutNd => {
            let l = RdMds::<LayoutNd<f32>, f64>::from_eigenpairs(
                &src.lambdas,
                &src.vectors_nm,
                &src.inv_sqrt_deg,
                src.num_nodes,
                src.num_modes,
            )
            .with_config(config)
            .generate()
            .map_err(core_err_to_js)?;
            Ok(JsLayoutNd::from_inner(l).into())
        }
        TargetKind::Manifold2d => unreachable!(),
    }
}
