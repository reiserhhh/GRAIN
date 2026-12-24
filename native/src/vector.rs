use crate::{invalid, pool};
use numpy::{
    ndarray::Array2, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use rayon::prelude::*;

type Input<'py> = PyReadonlyArray2<'py, f64>;
type Output<'py> = Bound<'py, PyArray2<f64>>;

// SIMD across centres preserves the accumulation order along coordinates.
// Do not form n_rows x n_centres matrices or use the cancellation-prone norm identity.
#[pyfunction]
fn nearest<'py>(
    py: Python<'py>,
    x: Input<'py>,
    centers: Input<'py>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (d, k) = (x.shape()[1], centers.shape()[0]);
    if d == 0 || k == 0 || centers.shape()[1] != d {
        return Err(invalid("incompatible centers"));
    }
    const LANES: usize = 16;
    let rows = x.as_slice()?;
    let c = centers.as_slice()?;
    let mut tiled = vec![[0.; LANES]; k.div_ceil(LANES) * d];
    for i in 0..k {
        for j in 0..d {
            tiled[i / LANES * d + j][i % LANES] = c[i * d + j];
        }
    }
    let label = |row: &[f64]| {
        let (mut best, mut id) = (f64::INFINITY, 0);
        for (block, tile) in tiled.chunks_exact(d).enumerate() {
            let mut score = [0.; LANES];
            for (&value, column) in row.iter().zip(tile) {
                for j in 0..LANES {
                    let v = value - column[j];
                    score[j] += v * v;
                }
            }
            for (j, &s) in score
                .iter()
                .take((k - block * LANES).min(LANES))
                .enumerate()
            {
                if s < best {
                    best = s;
                    id = (block * LANES + j) as i64;
                }
            }
        }
        id
    };
    let indices: Vec<i64> = match pool() {
        Some(p) if rows.len().saturating_mul(k) >= 65536 => {
            p.install(|| rows.par_chunks_exact(d).map(label).collect())
        }
        _ => rows.chunks_exact(d).map(label).collect(),
    };
    Ok(indices.into_pyarray(py))
}

#[pyfunction]
fn flow<'py>(
    py: Python<'py>,
    x: Input<'py>,
    rest: Input<'py>,
    target: Input<'py>,
    rates: (f64, f64),
    rotation: (f64, f64),
    decay: f64,
) -> PyResult<Output<'py>> {
    let (leak, g) = rates;
    let n = x.shape()[0];
    if x.shape() != [n, 2]
        || x.shape() != rest.shape()
        || x.shape() != target.shape()
        || leak + g <= 0.
    {
        return Err(invalid("invalid liquid inputs"));
    }
    let (x, r, u) = (x.as_slice()?, rest.as_slice()?, target.as_slice()?);
    let (c, s) = rotation;
    let mut out = Array2::zeros((n, 2));
    let f = |(block, y): (usize, &mut [f64])| {
        let start = block * 2048;
        for (i, pair) in y.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let j = start + 2 * i;
            let a = (leak * r[j] + g * u[j]) / (leak + g);
            let b = (leak * r[j + 1] + g * u[j + 1]) / (leak + g);
            let p = decay * (x[j] - a);
            let q = decay * (x[j + 1] - b);
            pair[0] = a + (c * p - s * q);
            pair[1] = b + (s * p + c * q);
        }
    };
    let dst = out.as_slice_mut().unwrap();
    if let Some(p) = pool().filter(|_| n >= 262144) {
        p.install(|| dst.par_chunks_mut(2048).enumerate().for_each(f));
    } else {
        dst.chunks_mut(2048).enumerate().for_each(f);
    }
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn combine<'py>(
    py: Python<'py>,
    x: Input<'py>,
    v: Input<'py>,
    width: usize,
) -> PyResult<(Output<'py>, Output<'py>)> {
    if width == 0
        || x.shape() != v.shape()
        || x.shape()[1] == 0
        || !x.shape()[1].is_multiple_of(width)
    {
        return Err(invalid("incompatible movement moments"));
    }
    let n = x.shape()[0];
    let stride = x.shape()[1];
    let (x, v) = (x.as_slice()?, v.as_slice()?);
    let mut points = Array2::<f64>::zeros((n, width));
    let mut errors = Array2::<f64>::zeros((n, width));
    let f = |(i, (point, se)): (usize, (&mut [f64], &mut [f64]))| {
        for h in (i * stride..(i + 1) * stride).step_by(width) {
            for j in 0..width {
                let p = 1. / v[h + j];
                point[j] += x[h + j] * p;
                se[j] += p;
            }
        }
        for j in 0..width {
            se[j] = 1. / se[j].sqrt();
            point[j] *= se[j] * se[j];
        }
    };
    let a = points.as_slice_mut().unwrap();
    let b = errors.as_slice_mut().unwrap();
    if let Some(p) = pool().filter(|_| x.len() >= 2097152) {
        p.install(|| {
            a.par_chunks_mut(width)
                .zip(b.par_chunks_mut(width))
                .enumerate()
                .for_each(f)
        });
    } else {
        a.chunks_mut(width)
            .zip(b.chunks_mut(width))
            .enumerate()
            .for_each(f);
    }
    Ok((points.into_pyarray(py), errors.into_pyarray(py)))
}

// Frozen text atlases have at most 16 SVD axes. Preserve the contiguous
// eight-lane pairwise sum (different from cdist's left fold in nearest).
#[pyfunction]
fn atlas_distances<'py>(
    py: Python<'py>,
    x: Input<'py>,
    centers: Input<'py>,
    variance: Option<Input<'py>>,
) -> PyResult<Output<'py>> {
    let (n, d, k) = (x.shape()[0], x.shape()[1], centers.shape()[0]);
    if !(1..=16).contains(&d)
        || k == 0
        || d != centers.shape()[1]
        || variance
            .as_ref()
            .is_some_and(|v| v.shape() != centers.shape())
    {
        return Err(invalid("expected a frozen atlas with 1..16 dimensions"));
    }
    let var = variance.as_ref().map(|v| v.as_slice()).transpose()?;
    let (x, c) = (x.as_slice()?, centers.as_slice()?);
    let mut out = Array2::zeros((n, k));
    let row = |(r, dst): (usize, &mut [f64])| {
        let a = &x[r * d..(r + 1) * d];
        for (j, y) in dst.iter_mut().enumerate() {
            let b = &c[j * d..(j + 1) * d];
            let mut sq = [0.; 16];
            for i in 0..d {
                sq[i] = (a[i] - b[i]).powi(2);
            }
            if let Some(v) = var {
                for i in 0..d {
                    sq[i] /= v[j * d + i];
                }
            }
            if d < 8 {
                *y = sq[..d].iter().sum();
                continue;
            }
            if d == 16 {
                for i in 0..8 {
                    sq[i] += sq[i + 8];
                }
            }
            *y = ((sq[0] + sq[1]) + (sq[2] + sq[3])) + ((sq[4] + sq[5]) + (sq[6] + sq[7]));
            if d < 16 {
                for z in &sq[8..d] {
                    *y += z;
                }
            }
        }
    };
    let dst = out.as_slice_mut().unwrap();
    if let Some(p) = pool().filter(|_| dst.len() >= 262144) {
        p.install(|| dst.par_chunks_mut(k).enumerate().for_each(row));
    } else {
        dst.chunks_mut(k).enumerate().for_each(row);
    }
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(atlas_distances, m)?)?;
    m.add_function(wrap_pyfunction!(nearest, m)?)?;
    m.add_function(wrap_pyfunction!(flow, m)?)?;
    m.add_function(wrap_pyfunction!(combine, m)?)?;
    Ok(())
}
