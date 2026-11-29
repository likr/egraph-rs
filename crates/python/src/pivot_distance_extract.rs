//! Pivot-major distance matrix (`f64`/`u32`/`u16`/`u8`) and `f32` tether extractors for Python.

use numpy::{
    PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods, ndarray::ArrayView2,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyBool;

use crate::array_extract::extract_f64_2d_raw;
use crate::errors::{dimension_mismatch_err, invalid_input_err, non_finite_value_err};
use crate::ffi_convert::is_non_sequence_container;

/// Compact pivot-major `(num_pivots, num_nodes)` distance buffer preserving unsigned integer
/// hop-distance representations (`u32`/`u16`/`u8`) without widening to `f64`.
#[derive(Debug, Clone)]
pub(crate) enum PivotDistanceMatrix {
    F64(Vec<f64>),
    U32(Vec<u32>),
    U16(Vec<u16>),
    U8(Vec<u8>),
}

impl PivotDistanceMatrix {
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U8(v) => v.len(),
        }
    }
}

fn flatten_view2<T: Copy>(view: ArrayView2<'_, T>) -> (Vec<T>, usize, usize) {
    let nrows = view.nrows();
    let ncols = view.ncols();
    let mut flat = Vec::with_capacity(nrows.saturating_mul(ncols));
    for row in view.rows() {
        for &val in row.iter() {
            flat.push(val);
        }
    }
    (flat, nrows, ncols)
}

/// Extracts a 2D pivot-major `(num_pivots, num_nodes)` array preserving `uint32`/`uint16`/`uint8`
/// dtypes and converting floating-point arrays or nested sequences to `f64` (preserving `+inf`).
pub(crate) fn extract_pivot_distances_2d(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(PivotDistanceMatrix, usize, usize)> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 2 {
            return Err(dimension_mismatch_err(format!(
                "{name} must be a 2D array of shape (num_pivots, num_nodes), got {}D",
                untyped.ndim()
            )));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, u32>>() {
            let (v, k, n) = flatten_view2(arr.as_array());
            return Ok((PivotDistanceMatrix::U32(v), k, n));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, u16>>() {
            let (v, k, n) = flatten_view2(arr.as_array());
            return Ok((PivotDistanceMatrix::U16(v), k, n));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, u8>>() {
            let (v, k, n) = flatten_view2(arr.as_array());
            return Ok((PivotDistanceMatrix::U8(v), k, n));
        }
    }
    let (v, k, n) = extract_f64_2d_raw(obj, name)?;
    Ok((PivotDistanceMatrix::F64(v), k, n))
}

/// Extracts a flat 1D `(num_pivots * num_nodes,)` or 2D `(num_pivots, num_nodes)` pivot distance
/// table preserving `uint32`/`uint16`/`uint8` dtypes and allowing `+inf` in floating-point inputs.
pub(crate) fn extract_pivot_distances_1d_or_2d(
    obj: &Bound<'_, PyAny>,
    expected_pivots: usize,
    expected_nodes: usize,
    name: &str,
) -> PyResult<PivotDistanceMatrix> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        match untyped.ndim() {
            2 => {
                let (mat, k, n) = extract_pivot_distances_2d(obj, name)?;
                if expected_nodes > 0 && n != expected_nodes {
                    return Err(dimension_mismatch_err(format!(
                        "{name} expected column count {expected_nodes}, got {n}"
                    )));
                }
                if expected_pivots > 0 && k != expected_pivots {
                    return Err(dimension_mismatch_err(format!(
                        "{name} expected {expected_pivots} pivot rows, got {k}"
                    )));
                }
                return Ok(mat);
            }
            1 => {
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u32>>() {
                    return Ok(PivotDistanceMatrix::U32(arr.as_array().to_vec()));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u16>>() {
                    return Ok(PivotDistanceMatrix::U16(arr.as_array().to_vec()));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
                    return Ok(PivotDistanceMatrix::U8(arr.as_array().to_vec()));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
                    return Ok(PivotDistanceMatrix::F64(arr.as_array().to_vec()));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
                    return Ok(PivotDistanceMatrix::F64(
                        arr.as_array().iter().map(|&v| f64::from(v)).collect(),
                    ));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
                    return Ok(PivotDistanceMatrix::F64(
                        arr.as_array().iter().map(|&v| v as f64).collect(),
                    ));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
                    return Ok(PivotDistanceMatrix::F64(
                        arr.as_array().iter().map(|&v| f64::from(v)).collect(),
                    ));
                }
                return Err(PyTypeError::new_err(format!(
                    "{name} NumPy array must have a numeric dtype (float64/float32/uint32/uint16/uint8)"
                )));
            }
            other => {
                return Err(dimension_mismatch_err(format!(
                    "{name} must be a 1D or 2D array, got {other}D"
                )));
            }
        }
    }

    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D or 2D numeric array or sequence"
        )));
    }
    // Check if first element is a nested sequence (2D) or scalar (1D).
    let mut iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a 1D or 2D numeric array or sequence"
        ))
    })?;
    let Some(first_res) = iter.next() else {
        return Ok(PivotDistanceMatrix::F64(Vec::new()));
    };
    let first = first_res?;
    if !first.is_instance_of::<PyBool>()
        && first.extract::<f64>().is_err()
        && first.try_iter().is_ok()
    {
        let (mat, k, n) = extract_pivot_distances_2d(obj, name)?;
        if expected_pivots > 0 && k != expected_pivots {
            return Err(dimension_mismatch_err(format!(
                "{name} expected {expected_pivots} pivot rows, got {k}"
            )));
        }
        if expected_nodes > 0 && n != expected_nodes {
            return Err(dimension_mismatch_err(format!(
                "{name} expected column count {expected_nodes}, got {n}"
            )));
        }
        return Ok(mat);
    }
    let mut flat = Vec::new();
    if first.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} entries must be numeric, not bool"
        )));
    }
    flat.push(
        first
            .extract::<f64>()
            .map_err(|_| PyTypeError::new_err(format!("{name} entries must be numeric")))?,
    );
    for item_res in iter {
        let item = item_res?;
        if item.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "{name} entries must be numeric, not bool"
            )));
        }
        flat.push(
            item.extract::<f64>()
                .map_err(|_| PyTypeError::new_err(format!("{name} entries must be numeric")))?,
        );
    }
    Ok(PivotDistanceMatrix::F64(flat))
}

/// Extracts a 1D `f32` numeric array (such as `edge_tether` weights), rejecting booleans and
/// non-finite entries.
pub(crate) fn extract_f32_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f32>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(dimension_mismatch_err(format!(
                "{name} must be a 1D array, got {}D",
                untyped.ndim()
            )));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
            let v: Vec<f32> = arr.as_array().to_vec();
            if v.iter().any(|x| !x.is_finite()) {
                return Err(non_finite_value_err(format!(
                    "{name} contains non-finite value"
                )));
            }
            return Ok(v);
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
            let mut out = Vec::with_capacity(arr.len());
            for &x in arr.as_array().iter() {
                let xf = x as f32;
                if !x.is_finite() || !xf.is_finite() {
                    return Err(non_finite_value_err(format!(
                        "{name} contains non-finite or overflowing value"
                    )));
                }
                out.push(xf);
            }
            return Ok(out);
        }
    }
    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D numeric array or sequence"
        )));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 1D numeric array or sequence"))
    })?;
    let mut out = Vec::new();
    for item_res in iter {
        let item = item_res?;
        if item.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "{name} entries must be numeric, not bool"
            )));
        }
        let x = item
            .extract::<f64>()
            .map_err(|_| PyTypeError::new_err(format!("{name} entries must be numeric")))?;
        let xf = x as f32;
        if !x.is_finite() || !xf.is_finite() {
            return Err(non_finite_value_err(format!(
                "{name} contains non-finite or overflowing value"
            )));
        }
        out.push(xf);
    }
    Ok(out)
}

fn extract_hop_scalar_u32(item: &Bound<'_, PyAny>, name: &str) -> PyResult<u32> {
    if item.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} entries must be unsigned integers, not bool"
        )));
    }
    let val: i128 = item.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} entries must be integer hop distances (use from_f64_pivots for floats)"
        ))
    })?;
    if val < 0 {
        return Err(invalid_input_err(format!(
            "{name} entries must be non-negative integers, got {val}"
        )));
    }
    u32::try_from(val)
        .map_err(|_| invalid_input_err(format!("{name} entry {val} exceeds u32::MAX")))
}

/// Extracts a 1D or 2D integer hop-distance array (`uint32`/`uint16`/`uint8`/`int32`/`int64`
/// or integer sequence), rejecting floating-point inputs fail-fast.
pub(crate) fn extract_hop_distances(
    obj: &Bound<'_, PyAny>,
    expected_nodes: usize,
    name: &str,
) -> PyResult<PivotDistanceMatrix> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        match untyped.ndim() {
            2 => {
                if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
                    let view = arr.as_array();
                    if expected_nodes > 0 && view.ncols() != expected_nodes {
                        return Err(dimension_mismatch_err(format!(
                            "{name} expected column count {expected_nodes}, got {}",
                            view.ncols()
                        )));
                    }
                    let mut out = Vec::with_capacity(view.len());
                    for &v in view.iter() {
                        if v < 0 || v > i64::from(u32::MAX) {
                            return Err(invalid_input_err(format!(
                                "{name} entry {v} must be in [0, {}]",
                                u32::MAX
                            )));
                        }
                        out.push(v as u32);
                    }
                    return Ok(PivotDistanceMatrix::U32(out));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
                    let view = arr.as_array();
                    if expected_nodes > 0 && view.ncols() != expected_nodes {
                        return Err(dimension_mismatch_err(format!(
                            "{name} expected column count {expected_nodes}, got {}",
                            view.ncols()
                        )));
                    }
                    let mut out = Vec::with_capacity(view.len());
                    for &v in view.iter() {
                        if v < 0 {
                            return Err(invalid_input_err(format!(
                                "{name} entry {v} must be non-negative"
                            )));
                        }
                        out.push(v as u32);
                    }
                    return Ok(PivotDistanceMatrix::U32(out));
                }
                let (mat, _k, n) = extract_pivot_distances_2d(obj, name)?;
                if matches!(mat, PivotDistanceMatrix::F64(_)) {
                    return Err(PyTypeError::new_err(format!(
                        "{name} must have an integer dtype (uint32/uint16/uint8/int32/int64); use from_f64_pivots for floats"
                    )));
                }
                if expected_nodes > 0 && n != expected_nodes {
                    return Err(dimension_mismatch_err(format!(
                        "{name} expected column count {expected_nodes}, got {n}"
                    )));
                }
                return Ok(mat);
            }
            1 => {
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u32>>() {
                    return Ok(PivotDistanceMatrix::U32(arr.as_array().to_vec()));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u16>>() {
                    return Ok(PivotDistanceMatrix::U16(arr.as_array().to_vec()));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
                    return Ok(PivotDistanceMatrix::U8(arr.as_array().to_vec()));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
                    let mut out = Vec::with_capacity(arr.len());
                    for &v in arr.as_array().iter() {
                        if v < 0 || v > i64::from(u32::MAX) {
                            return Err(invalid_input_err(format!(
                                "{name} entry {v} must be in [0, {}]",
                                u32::MAX
                            )));
                        }
                        out.push(v as u32);
                    }
                    return Ok(PivotDistanceMatrix::U32(out));
                }
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
                    let mut out = Vec::with_capacity(arr.len());
                    for &v in arr.as_array().iter() {
                        if v < 0 {
                            return Err(invalid_input_err(format!(
                                "{name} entry {v} must be non-negative"
                            )));
                        }
                        out.push(v as u32);
                    }
                    return Ok(PivotDistanceMatrix::U32(out));
                }
                return Err(PyTypeError::new_err(format!(
                    "{name} must have an integer dtype (uint32/uint16/uint8/int32/int64); use from_f64_pivots for floats"
                )));
            }
            other => {
                return Err(dimension_mismatch_err(format!(
                    "{name} must be a 1D or 2D integer array, got {other}D"
                )));
            }
        }
    }
    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D or 2D integer array or sequence"
        )));
    }
    let mut iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a 1D or 2D integer array or sequence"
        ))
    })?;
    let Some(first_res) = iter.next() else {
        return Ok(PivotDistanceMatrix::U32(Vec::new()));
    };
    let first = first_res?;
    if !first.is_instance_of::<PyBool>()
        && first.extract::<i128>().is_err()
        && first.try_iter().is_ok()
    {
        let mut flat = Vec::new();
        let mut parse_row = |row: Bound<'_, PyAny>| -> PyResult<()> {
            let mut row_len = 0usize;
            for item_res in row.try_iter()? {
                flat.push(extract_hop_scalar_u32(&item_res?, name)?);
                row_len += 1;
            }
            if expected_nodes > 0 && row_len != expected_nodes {
                return Err(dimension_mismatch_err(format!(
                    "{name} expected column count {expected_nodes}, got {row_len}"
                )));
            }
            Ok(())
        };
        parse_row(first)?;
        for row_res in iter {
            parse_row(row_res?)?;
        }
        return Ok(PivotDistanceMatrix::U32(flat));
    }
    let mut flat = vec![extract_hop_scalar_u32(&first, name)?];
    for item_res in iter {
        flat.push(extract_hop_scalar_u32(&item_res?, name)?);
    }
    Ok(PivotDistanceMatrix::U32(flat))
}
