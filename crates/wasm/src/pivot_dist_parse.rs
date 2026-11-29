//! Typed pivot-major distance buffer parsers (`Float64Array`/`Uint32Array`/`Uint16Array`/`Uint8Array`)
//! for WebAssembly bindings.

use wasm_bindgen::{JsCast, prelude::*};

use crate::js_convert::{invalid_input_err, parse_non_negative_u32};

/// Compact pivot-major `(numPivots * numNodes)` distance buffer preserving unsigned integer
/// hop-distance typed arrays (`Uint32Array`/`Uint16Array`/`Uint8Array`) without widening to `f64`.
#[derive(Debug, Clone)]
pub(crate) enum JsPivotDistBuf {
    F64(Vec<f64>),
    U32(Vec<u32>),
    U16(Vec<u16>),
    U8(Vec<u8>),
}

impl JsPivotDistBuf {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U8(v) => v.len(),
        }
    }
}

fn is_non_sequence_js_container(val: &JsValue) -> bool {
    val.is_null()
        || val.is_undefined()
        || val.is_string()
        || !val.is_object()
        || val.is_instance_of::<js_sys::Set>()
        || val.is_instance_of::<js_sys::Map>()
}

/// Parses a `Float64Array`, `Float32Array`, `Uint32Array`, `Uint16Array`, `Uint8Array`,
/// or numeric iterable into a compact [`JsPivotDistBuf`].
pub(crate) fn parse_pivot_distances(val: &JsValue, name: &str) -> Result<JsPivotDistBuf, JsValue> {
    if let Some(arr) = val.dyn_ref::<js_sys::Uint32Array>() {
        return Ok(JsPivotDistBuf::U32(arr.to_vec()));
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Uint16Array>() {
        return Ok(JsPivotDistBuf::U16(arr.to_vec()));
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Uint8Array>() {
        return Ok(JsPivotDistBuf::U8(arr.to_vec()));
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Float64Array>() {
        return Ok(JsPivotDistBuf::F64(arr.to_vec()));
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Float32Array>() {
        return Ok(JsPivotDistBuf::F64(
            arr.to_vec().into_iter().map(f64::from).collect(),
        ));
    }
    if is_non_sequence_js_container(val) {
        return Err(invalid_input_err(format!(
            "{name} must be a Float64Array, Uint32Array, Uint16Array, Uint8Array, or numeric array"
        )));
    }
    let iter = js_sys::try_iter(val)
        .map_err(|err| invalid_input_err(format!("failed to iterate {name}: {err:?}")))?
        .ok_or_else(|| {
            invalid_input_err(format!(
                "{name} must be a Float64Array, Uint32Array, Uint16Array, Uint8Array, or numeric array"
            ))
        })?;
    let mut out = Vec::new();
    for item_res in iter {
        let item =
            item_res.map_err(|err| invalid_input_err(format!("failed to read {name}: {err:?}")))?;
        let num = item
            .as_f64()
            .ok_or_else(|| invalid_input_err(format!("{name} entries must be numbers")))?;
        out.push(num);
    }
    Ok(JsPivotDistBuf::F64(out))
}

/// Parses an integer hop-distance buffer (`Uint32Array`/`Uint16Array`/`Uint8Array`/`Int32Array`
/// or integer array), rejecting floating-point typed arrays with `InvalidInput`.
pub(crate) fn parse_hop_pivot_distances(
    val: &JsValue,
    name: &str,
) -> Result<JsPivotDistBuf, JsValue> {
    if let Some(arr) = val.dyn_ref::<js_sys::Uint32Array>() {
        return Ok(JsPivotDistBuf::U32(arr.to_vec()));
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Uint16Array>() {
        return Ok(JsPivotDistBuf::U16(arr.to_vec()));
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Uint8Array>() {
        return Ok(JsPivotDistBuf::U8(arr.to_vec()));
    }
    if let Some(arr) = val.dyn_ref::<js_sys::Int32Array>() {
        let mut out = Vec::with_capacity(arr.length() as usize);
        for v in arr.to_vec() {
            if v < 0 {
                return Err(invalid_input_err(format!(
                    "{name} entries must be non-negative integers, got {v}"
                )));
            }
            out.push(v as u32);
        }
        return Ok(JsPivotDistBuf::U32(out));
    }
    if val.is_instance_of::<js_sys::Float64Array>() || val.is_instance_of::<js_sys::Float32Array>()
    {
        return Err(invalid_input_err(format!(
            "{name} must be an integer array (Uint32Array/Uint16Array/Uint8Array); use fromF64Pivots for floats"
        )));
    }
    if is_non_sequence_js_container(val) {
        return Err(invalid_input_err(format!(
            "{name} must be a Uint32Array, Uint16Array, Uint8Array, or integer array"
        )));
    }
    let iter = js_sys::try_iter(val)
        .map_err(|err| invalid_input_err(format!("failed to iterate {name}: {err:?}")))?
        .ok_or_else(|| {
            invalid_input_err(format!(
                "{name} must be a Uint32Array, Uint16Array, Uint8Array, or integer array"
            ))
        })?;
    let mut out = Vec::new();
    for item_res in iter {
        let item =
            item_res.map_err(|err| invalid_input_err(format!("failed to read {name}: {err:?}")))?;
        let num = item.as_f64().ok_or_else(|| {
            invalid_input_err(format!(
                "{name} entries must be non-negative integers (use fromF64Pivots for floats)"
            ))
        })?;
        out.push(parse_non_negative_u32(num, name)?);
    }
    Ok(JsPivotDistBuf::U32(out))
}
