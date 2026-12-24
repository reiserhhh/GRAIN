use crate::{invalid, pool};
use numpy::{
    ndarray::Array2, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

type VecIds<'py> = Bound<'py, PyArray1<i64>>;
type Matrix<'py> = Bound<'py, PyArray2<f64>>;
type Ids<'py> = PyReadonlyArray1<'py, i64>;

// Write decimal IDs directly to NumPy's fixed-width UCS4 layout, without
// allocating one Python string per event. Keep NumPy's lexical sort order.
#[pyfunction]
fn decimal_ids<'py>(
    py: Python<'py>,
    values: Ids<'py>,
    width: usize,
) -> PyResult<Bound<'py, PyArray2<u32>>> {
    if !(1..=24).contains(&width) {
        return Err(invalid("invalid decimal width"));
    }
    let x = values.as_slice()?;
    let mut out = Array2::zeros((x.len(), width));
    for (&v, row) in x
        .iter()
        .zip(out.as_slice_mut().unwrap().chunks_exact_mut(width))
    {
        let mut n = v.unsigned_abs();
        let mut k = 0;
        loop {
            if k >= width {
                return Err(invalid("decimal width too small"));
            }
            row[k] = 48 + (n % 10) as u32;
            k += 1;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        if v < 0 {
            if k >= width {
                return Err(invalid("decimal width too small"));
            }
            row[k] = 45;
            k += 1;
        }
        row[..k].reverse();
    }
    Ok(out.into_pyarray(py))
}

// NumPy Unicode is native-endian UCS4. Trailing padding is not part of the ID.
fn strings(data: &[u32], width: usize) -> PyResult<impl Iterator<Item = &[u32]>> {
    if width == 0 {
        return Err(invalid("empty ID width"));
    }
    Ok(data.chunks_exact(width).map(|s| {
        let end = s.iter().rposition(|&u| u != 0).map_or(0, |j| j + 1);
        &s[..end]
    }))
}
#[pyfunction]
fn digest_ids(ids: PyReadonlyArray2<'_, u32>) -> PyResult<Vec<String>> {
    let rows: Vec<_> = strings(ids.as_slice()?, ids.shape()[1])?.collect();
    fn digest(row: &&[u32]) -> Result<String, ()> {
        let s = row
            .iter()
            .map(|&u| char::from_u32(u))
            .collect::<Option<String>>()
            .ok_or(())?;
        const HEX: &[u8] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for b in Sha256::digest(s.as_bytes()) {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 15) as usize] as char);
        }
        Ok(out)
    }
    let result: Result<Vec<_>, _> = match pool() {
        Some(p) if rows.len() >= 1024 => p.install(|| rows.par_iter().map(digest).collect()),
        _ => rows.iter().map(digest).collect(),
    };
    result.map_err(|_| invalid("invalid Unicode ID"))
}

#[pyfunction]
fn intern<'py>(
    py: Python<'py>,
    ids: PyReadonlyArray2<'py, u32>,
) -> PyResult<(VecIds<'py>, VecIds<'py>)> {
    let mut ids_seen = HashMap::new();
    let mut codes = Vec::with_capacity(ids.shape()[0]);
    let mut distinct = vec![];
    for (i, key) in strings(ids.as_slice()?, ids.shape()[1])?.enumerate() {
        let id = *ids_seen.entry(key).or_insert_with(|| {
            distinct.push((key, i, distinct.len()));
            distinct.len() - 1
        });
        codes.push(id as i64);
    }
    distinct.sort_unstable_by_key(|r| r.0);
    let mut remap = vec![0i64; distinct.len()];
    let mut first = Vec::with_capacity(distinct.len());
    for (j, (_, i, id)) in distinct.into_iter().enumerate() {
        first.push(i as i64);
        remap[id] = j as i64;
    }
    for id in &mut codes {
        *id = remap[*id as usize];
    }
    Ok((first.into_pyarray(py), codes.into_pyarray(py)))
}

// A bounded counting table replaces two sorts on dense panel grids. Keep
// NumPy's increasing key order AND the original first row of each group.
#[pyfunction]
fn dense_groups<'py>(
    py: Python<'py>,
    flat: Ids<'py>,
    span: usize,
    return_first: bool,
) -> PyResult<(VecIds<'py>, Option<VecIds<'py>>)> {
    let keys = flat.as_slice()?;
    if span > keys.len().saturating_mul(4) {
        return Err(invalid("sparse group grid"));
    }
    let mut slots = vec![-1_i64; span];
    for (i, &key) in keys.iter().enumerate().rev() {
        let slot = slots
            .get_mut(key as usize)
            .ok_or_else(|| invalid("invalid group key"))?;
        *slot = i as i64;
    }
    let mut first = return_first.then(|| Vec::with_capacity(span.min(keys.len())));
    let mut next = 0;
    for slot in &mut slots {
        if *slot >= 0 {
            if let Some(rows) = &mut first {
                rows.push(*slot);
            }
            *slot = next;
            next += 1;
        }
    }
    let ids: Vec<_> = keys.iter().map(|&k| slots[k as usize]).collect();
    Ok((ids.into_pyarray(py), first.map(|v| v.into_pyarray(py))))
}

#[pyfunction]
fn averages<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    keys: Ids<'py>,
) -> PyResult<(Matrix<'py>, VecIds<'py>)> {
    let (n, d) = (x.shape()[0], x.shape()[1]);
    let keys = keys.as_slice()?;
    let x = x.as_slice()?;
    if n == 0
        || d == 0
        || keys.len() != n
        || keys
            .iter()
            .any(|&k| k < 0 || k as usize > n.saturating_mul(2))
    {
        return Err(invalid("expected dense group codes"));
    }
    let size = *keys.iter().max().unwrap() as usize + 1;
    let mut counts = vec![0i64; size];
    let mut means = Array2::<f64>::zeros((size, d));
    let data = means.as_slice_mut().unwrap();
    for (&key, row) in keys.iter().zip(x.chunks_exact(d)) {
        let k = key as usize;
        counts[k] += 1;
        for (a, &b) in data[k * d..(k + 1) * d].iter_mut().zip(row) {
            *a += b;
        }
    }
    for (row, count) in data.chunks_exact_mut(d).zip(&counts) {
        if *count > 1 {
            for a in row {
                *a /= *count as f64;
            }
        }
    }
    Ok((means.into_pyarray(py), counts.into_pyarray(py)))
}

// Return the stable counting permutation only for compact, zero-based grids.
// Scene bounds and equal lengths are checked by cells before this call.
fn dense_order(p: &[i64], t: &[i64], s: &[i64], scenes: usize) -> Option<Vec<usize>> {
    let extent = |axis: &[i64]| {
        if axis.iter().any(|&k| k < 0) {
            return None;
        }
        usize::try_from(*axis.iter().max()?).ok()?.checked_add(1)
    };
    let days = extent(t)?;
    let span = extent(p)?.checked_mul(days)?.checked_mul(scenes)?;
    if span > p.len().saturating_mul(4) {
        return None;
    }
    let key = |i: usize| (p[i] as usize * days + t[i] as usize) * scenes + s[i] as usize;
    let mut cursor = vec![0usize; span];
    for i in 0..p.len() {
        cursor[key(i)] += 1;
    }
    let mut start = 0;
    for c in &mut cursor {
        let count = *c;
        *c = start;
        start += count;
    }
    let mut order = vec![0; p.len()];
    for i in 0..p.len() {
        let dst = &mut cursor[key(i)];
        order[*dst] = i;
        *dst += 1;
    }
    Some(order)
}

// Group a ragged panel by person, occasion, scene. Stable within-cell order
// preserves the original accumulation order. Parallelism is across cells.
type Cells<'py> = (Matrix<'py>, VecIds<'py>, VecIds<'py>);
#[pyfunction]
fn cells<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    person: Ids<'py>,
    day: Ids<'py>,
    scene: Ids<'py>,
    center: PyReadonlyArray2<'py, f64>,
) -> PyResult<Cells<'py>> {
    let n = x.shape()[0];
    let d = x.shape()[1];
    let (p, t, s) = (person.as_slice()?, day.as_slice()?, scene.as_slice()?);
    if n == 0
        || d == 0
        || [p.len(), t.len(), s.len()].iter().any(|&k| k != n)
        || center.shape()[1] != d
        || s.iter().any(|&e| e < 0 || e as usize >= center.shape()[0])
    {
        return Err(invalid("incompatible measurement cells"));
    }
    let x = x.as_slice()?;
    let c = center.as_slice()?;
    let workers = pool().filter(|_| n >= 65536);
    let order = dense_order(p, t, s, center.shape()[0]).unwrap_or_else(|| {
        let mut order: Vec<_> = (0..n).collect();
        let key = |&i: &usize| (p[i], t[i], s[i], i);
        if let Some(pool) = workers {
            pool.install(|| order.par_sort_unstable_by_key(key));
        } else {
            order.sort_unstable_by_key(key);
        }
        order
    });
    let mut start = vec![0];
    for j in 1..n {
        let (a, b) = (order[j - 1], order[j]);
        if p[a] != p[b] || t[a] != t[b] || s[a] != s[b] {
            start.push(j);
        }
    }
    let first: Vec<i64> = start.iter().map(|&i| order[i] as i64).collect();
    start.push(n);
    let cnt: Vec<i64> = start.windows(2).map(|w| (w[1] - w[0]) as i64).collect();
    let mut y = Array2::<f64>::zeros((first.len(), d));
    let reduce = |(j, out): (usize, &mut [f64])| {
        let offset = s[first[j] as usize] as usize * d;
        let center = &c[offset..offset + d];
        for &i in &order[start[j]..start[j + 1]] {
            for ((a, &b), &m) in out.iter_mut().zip(&x[i * d..(i + 1) * d]).zip(center) {
                *a += b - m;
            }
        }
        for a in out {
            *a /= cnt[j] as f64;
        }
    };
    let target = y.as_slice_mut().unwrap();
    if let Some(pool) = workers {
        pool.install(|| target.par_chunks_mut(d).enumerate().for_each(reduce));
    } else {
        target.chunks_mut(d).enumerate().for_each(reduce);
    }
    Ok((
        y.into_pyarray(py),
        first.into_pyarray(py),
        cnt.into_pyarray(py),
    ))
}

#[pyfunction]
fn histogram<'py>(
    py: Python<'py>,
    users: Ids<'py>,
    labels: Ids<'py>,
    width: usize,
) -> PyResult<Matrix<'py>> {
    let (u, l) = (users.as_slice()?, labels.as_slice()?);
    if width == 0
        || u.len() != l.len()
        || u.iter().any(|&i| i < 0 || i as usize >= u.len())
        || l.iter().any(|&i| i < 0 || i as usize >= width)
    {
        return Err(invalid("invalid node coordinates"));
    }
    let rows = (u.iter().max().copied().unwrap_or(-1) + 1) as usize;
    if rows
        .checked_mul(width)
        .is_none_or(|n| n > isize::MAX as usize / 8)
    {
        return Err(invalid("invalid histogram size"));
    }
    let mut counts = Array2::zeros((rows, width));
    for (&i, &j) in u.iter().zip(l) {
        counts[(i as usize, j as usize)] += 1.;
    }
    Ok(counts.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dense_groups, m)?)?;
    m.add_function(wrap_pyfunction!(decimal_ids, m)?)?;
    m.add_function(wrap_pyfunction!(histogram, m)?)?;
    m.add_function(wrap_pyfunction!(digest_ids, m)?)?;
    m.add_function(wrap_pyfunction!(intern, m)?)?;
    m.add_function(wrap_pyfunction!(averages, m)?)?;
    m.add_function(wrap_pyfunction!(cells, m)?)?;
    Ok(())
}
