//! Pivot-major distance matrix (`f64`/`u32`/`u16`/`u8`) and `f32` tether extractors for Python.

use numpy::ndarray::{ArrayView1, ArrayView2};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::array_extract::extract_f64_2d_raw;
use crate::errors::{dimension_mismatch_err, invalid_input_err, non_finite_value_err};
use crate::ffi_convert::{is_bool_like, is_non_sequence_container};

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

fn convert_view1_to_f64<T: Copy>(view: ArrayView1<'_, T>, f: impl Fn(T) -> f64) -> Vec<f64> {
    view.iter().map(|&v| f(v)).collect()
}

fn convert_view1_to_f32<T: Copy>(
    view: ArrayView1<'_, T>,
    name: &str,
    f: impl Fn(T) -> f64,
) -> PyResult<Vec<f32>> {
    let mut out = Vec::with_capacity(view.len());
    for &v in view.iter() {
        let x = f(v);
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

fn convert_int_iter_to_u32<T: Copy + TryInto<u32> + std::fmt::Display>(
    iter: impl Iterator<Item = T>,
    cap: usize,
    name: &str,
) -> PyResult<Vec<u32>> {
    let mut out = Vec::with_capacity(cap);
    for v in iter {
        let u = v.try_into().map_err(|_| {
            invalid_input_err(format!("{name} entry {v} must be in [0, {}]", u32::MAX))
        })?;
        out.push(u);
    }
    Ok(out)
}

fn extract_f64_scalar(item: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    if is_bool_like(item) {
        return Err(PyTypeError::new_err(format!(
            "{name} entries must be numeric, not bool"
        )));
    }
    item.extract::<f64>()
        .map_err(|_| PyTypeError::new_err(format!("{name} entries must be numeric")))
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

fn extract_pivot_distances_1d_ndarray(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<PivotDistanceMatrix> {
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
    macro_rules! to_f64_1d {
        ($ty:ty, $conv:expr) => {
            if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, $ty>>() {
                return Ok(PivotDistanceMatrix::F64(convert_view1_to_f64(
                    arr.as_array(),
                    $conv,
                )));
            }
        };
    }
    to_f64_1d!(f32, f64::from);
    to_f64_1d!(i64, |v| v as f64);
    to_f64_1d!(i32, f64::from);
    to_f64_1d!(u64, |v| v as f64);
    to_f64_1d!(i16, f64::from);
    to_f64_1d!(i8, f64::from);
    Err(PyTypeError::new_err(format!(
        "{name} NumPy array must have a numeric dtype (float64/float32/uint32/uint16/uint8)"
    )))
}

fn extract_nested_rows<'py, T>(
    first: Bound<'py, PyAny>,
    iter: Bound<'py, pyo3::types::PyIterator>,
    expected_nodes: usize,
    name: &str,
    row_kind: &str,
    parse_scalar: impl Fn(&Bound<'py, PyAny>, &str) -> PyResult<T>,
) -> PyResult<(Vec<T>, usize, usize)> {
    let mut flat = Vec::new();
    let mut nrows = 0usize;
    let mut ncols: Option<usize> = None;
    let mut parse_row = |row: Bound<'py, PyAny>| -> PyResult<()> {
        if is_non_sequence_container(&row) {
            return Err(PyTypeError::new_err(format!(
                "{name} rows must be {row_kind} sequences"
            )));
        }
        let inner = row.try_iter().map_err(|_| {
            PyTypeError::new_err(format!("{name} rows must be {row_kind} sequences"))
        })?;
        let mut row_len = 0usize;
        for elem_res in inner {
            flat.push(parse_scalar(&elem_res?, name)?);
            row_len += 1;
        }
        match ncols {
            None => ncols = Some(row_len),
            Some(exp) if row_len != exp => {
                return Err(dimension_mismatch_err(format!(
                    "{name} has ragged row {nrows}: expected {exp} columns, got {row_len}"
                )));
            }
            Some(_) => {}
        }
        check_cols_2d(row_len, expected_nodes, name)?;
        nrows += 1;
        Ok(())
    };
    parse_row(first)?;
    for row_res in iter {
        parse_row(row_res?)?;
    }
    Ok((flat, nrows, ncols.unwrap_or(0)))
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
        return match untyped.ndim() {
            2 => {
                let (mat, k, n) = extract_pivot_distances_2d(obj, name)?;
                check_cols_2d(n, expected_nodes, name)?;
                if expected_pivots > 0 && k != expected_pivots {
                    return Err(dimension_mismatch_err(format!(
                        "{name} expected {expected_pivots} pivot rows, got {k}"
                    )));
                }
                Ok(mat)
            }
            1 => extract_pivot_distances_1d_ndarray(obj, name),
            other => Err(dimension_mismatch_err(format!(
                "{name} must be a 1D or 2D array, got {other}D"
            ))),
        };
    }

    if is_non_sequence_container(obj) {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D or 2D numeric array or sequence"
        )));
    }
    let mut iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a 1D or 2D numeric array or sequence"
        ))
    })?;
    let Some(first_res) = iter.next() else {
        return Ok(PivotDistanceMatrix::F64(Vec::new()));
    };
    let first = first_res?;
    if !is_bool_like(&first) && first.extract::<f64>().is_err() {
        if is_non_sequence_container(&first) {
            return Err(PyTypeError::new_err(format!(
                "{name} rows must be numeric sequences"
            )));
        }
        if first.try_iter().is_ok() {
            let (flat, nrows, _ncols) = extract_nested_rows(
                first,
                iter,
                expected_nodes,
                name,
                "numeric",
                extract_f64_scalar,
            )?;
            if expected_pivots > 0 && nrows != expected_pivots {
                return Err(dimension_mismatch_err(format!(
                    "{name} expected {expected_pivots} pivot rows, got {nrows}"
                )));
            }
            return Ok(PivotDistanceMatrix::F64(flat));
        }
    }
    let mut flat = vec![extract_f64_scalar(&first, name)?];
    for item_res in iter {
        flat.push(extract_f64_scalar(&item_res?, name)?);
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
        macro_rules! to_f32_1d {
            ($ty:ty, $conv:expr) => {
                if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, $ty>>() {
                    return convert_view1_to_f32(arr.as_array(), name, $conv);
                }
            };
        }
        to_f32_1d!(f64, |v| v);
        to_f32_1d!(i64, |v| v as f64);
        to_f32_1d!(i32, f64::from);
        to_f32_1d!(u64, |v| v as f64);
        to_f32_1d!(u32, f64::from);
        to_f32_1d!(i16, f64::from);
        to_f32_1d!(u16, f64::from);
        to_f32_1d!(i8, f64::from);
        to_f32_1d!(u8, f64::from);
        return Err(PyTypeError::new_err(format!(
            "{name} NumPy array must have a numeric dtype"
        )));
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
        let x = extract_f64_scalar(&item_res?, name)?;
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
    if is_bool_like(item) {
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

fn check_cols_2d(ncols: usize, expected_nodes: usize, name: &str) -> PyResult<()> {
    if expected_nodes > 0 && ncols != expected_nodes {
        return Err(dimension_mismatch_err(format!(
            "{name} expected column count {expected_nodes}, got {ncols}"
        )));
    }
    Ok(())
}

fn convert_int_view2_to_u32<T: Copy + TryInto<u32> + std::fmt::Display>(
    view: ArrayView2<'_, T>,
    name: &str,
) -> PyResult<Vec<u32>> {
    let mut out = Vec::with_capacity(view.len());
    for row in view.rows() {
        for &v in row.iter() {
            let u = v.try_into().map_err(|_| {
                invalid_input_err(format!("{name} entry {v} must be in [0, {}]", u32::MAX))
            })?;
            out.push(u);
        }
    }
    Ok(out)
}

fn extract_hop_ndarray_2d(
    obj: &Bound<'_, PyAny>,
    expected_nodes: usize,
    name: &str,
) -> PyResult<PivotDistanceMatrix> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, u32>>() {
        let (v, _k, n) = flatten_view2(arr.as_array());
        check_cols_2d(n, expected_nodes, name)?;
        return Ok(PivotDistanceMatrix::U32(v));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, u16>>() {
        let (v, _k, n) = flatten_view2(arr.as_array());
        check_cols_2d(n, expected_nodes, name)?;
        return Ok(PivotDistanceMatrix::U16(v));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, u8>>() {
        let (v, _k, n) = flatten_view2(arr.as_array());
        check_cols_2d(n, expected_nodes, name)?;
        return Ok(PivotDistanceMatrix::U8(v));
    }
    macro_rules! widen_2d {
        ($ty:ty) => {
            if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, $ty>>() {
                let view = arr.as_array();
                check_cols_2d(view.ncols(), expected_nodes, name)?;
                return Ok(PivotDistanceMatrix::U32(convert_int_view2_to_u32(
                    view, name,
                )?));
            }
        };
    }
    widen_2d!(i64);
    widen_2d!(i32);
    widen_2d!(u64);
    widen_2d!(i16);
    widen_2d!(i8);
    Err(PyTypeError::new_err(format!(
        "{name} must have an integer dtype (uint32/uint16/uint8/int32/int64); use from_f64_pivots for floats"
    )))
}

fn extract_hop_ndarray_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<PivotDistanceMatrix> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u32>>() {
        return Ok(PivotDistanceMatrix::U32(arr.as_array().to_vec()));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u16>>() {
        return Ok(PivotDistanceMatrix::U16(arr.as_array().to_vec()));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
        return Ok(PivotDistanceMatrix::U8(arr.as_array().to_vec()));
    }
    macro_rules! widen_1d {
        ($ty:ty) => {
            if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, $ty>>() {
                let view = arr.as_array();
                let out = convert_int_iter_to_u32(view.iter().copied(), view.len(), name)?;
                return Ok(PivotDistanceMatrix::U32(out));
            }
        };
    }
    widen_1d!(i64);
    widen_1d!(i32);
    widen_1d!(u64);
    widen_1d!(i16);
    widen_1d!(i8);
    Err(PyTypeError::new_err(format!(
        "{name} must have an integer dtype (uint32/uint16/uint8/int32/int64); use from_f64_pivots for floats"
    )))
}

/// Extracts a 1D or 2D integer hop-distance array (`uint32`/`uint16`/`uint8`/`int32`/`int64`
/// or integer sequence), rejecting floating-point inputs fail-fast.
pub(crate) fn extract_hop_distances(
    obj: &Bound<'_, PyAny>,
    expected_nodes: usize,
    name: &str,
) -> PyResult<PivotDistanceMatrix> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        return match untyped.ndim() {
            2 => extract_hop_ndarray_2d(obj, expected_nodes, name),
            1 => extract_hop_ndarray_1d(obj, name),
            other => Err(dimension_mismatch_err(format!(
                "{name} must be a 1D or 2D integer array, got {other}D"
            ))),
        };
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
    if !is_bool_like(&first) && first.extract::<i128>().is_err() {
        if is_non_sequence_container(&first) {
            return Err(PyTypeError::new_err(format!(
                "{name} rows must be integer sequences"
            )));
        }
        if first.try_iter().is_ok() {
            let (flat, _, _) = extract_nested_rows(
                first,
                iter,
                expected_nodes,
                name,
                "integer",
                extract_hop_scalar_u32,
            )?;
            return Ok(PivotDistanceMatrix::U32(flat));
        }
    }
    let mut flat = vec![extract_hop_scalar_u32(&first, name)?];
    for item_res in iter {
        flat.push(extract_hop_scalar_u32(&item_res?, name)?);
    }
    Ok(PivotDistanceMatrix::U32(flat))
}
