use crate::{invalid, pool};
use numpy::{
    ndarray::Array2, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use rayon::prelude::*;

// A is I + Z' R^-1 Z, positive definite even for a zero random effect.
fn solve(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    for i in 0..n {
        for j in 0..=i {
            let mut x = a[i * n + j];
            for k in 0..j {
                x -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !x.is_finite() || x <= 0. {
                    return false;
                }
                a[i * n + i] = x.sqrt();
            } else {
                a[i * n + j] = x / a[j * n + j];
                b[i] -= a[i * n + j] * b[j];
            }
        }
        b[i] /= a[i * n + i];
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= a[j * n + i] * b[j];
        }
        b[i] /= a[i * n + i];
    }
    true
}
type Ids<'py> = PyReadonlyArray1<'py, i64>;
type Matrix<'py> = PyReadonlyArray2<'py, f64>;
type Solution<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn crossed<'py>(
    py: Python<'py>,
    rows: Ids<'py>,
    cols: Ids<'py>,
    u: Matrix<'py>,
    v: Matrix<'py>,
    w: Matrix<'py>,
    prior: PyReadonlyArray1<'py, f64>,
    regularize: bool,
) -> PyResult<Solution<'py>> {
    let (a, b) = (rows.as_slice()?, cols.as_slice()?);
    let (n, d) = (w.shape()[0], w.shape()[1]);
    let (h, k) = (u.shape()[0], v.shape()[0]);
    if k > 128
        || n == 0
        || d == 0
        || h > n
        || k > n
        || u.shape()[1] != d
        || v.shape()[1] != d
        || a.len() != n
        || b.len() != n
        || prior.shape()[0] != d
        || a.iter().any(|&i| i < 0 || i as usize >= h)
        || b.iter().any(|&i| i < 0 || i as usize >= k)
    {
        return Err(invalid("incompatible variance components"));
    }
    let (u, v, w, q) = (
        u.as_slice()?,
        v.as_slice()?,
        w.as_slice()?,
        prior.as_slice()?,
    );
    let mut output = vec![0.; d * n];
    let mut var = vec![0.; d];
    let run = |(j, (values, variance)): (usize, (&mut [f64], &mut f64))| {
        let mut total = vec![0.; h];
        let mut root = vec![0.; k];
        for i in 0..k {
            root[i] = v[i * d + j].sqrt();
        }
        for i in 0..n {
            total[a[i] as usize] += w[i * d + j];
        }
        let mut shrink = vec![0.; h];
        for i in 0..h {
            shrink[i] = 1. / (1. + total[i] * u[i * d + j]);
        }
        let mut mat = vec![0.; k * k];
        let mut rhs = vec![0.; k];
        let mut tmp = vec![0.; h];
        for i in 0..n {
            let r = a[i] as usize;
            let c = b[i] as usize;
            let x = w[i * d + j];
            values[i] = x * shrink[r];
            rhs[c] += values[i] * root[c];
            mat[c * k + c] += x * v[c * d + j];
        }
        // Apply the Schur complement columnwise. No n-by-n allocation.
        for col in 0..k {
            mat[col * k + col] += 1.;
            tmp.fill(0.);
            for i in 0..n {
                if b[i] as usize == col {
                    tmp[a[i] as usize] += w[i * d + j] * root[col];
                }
            }
            for i in 0..n {
                let r = a[i] as usize;
                let c = b[i] as usize;
                if c >= col {
                    mat[c * k + col] -=
                        w[i * d + j] * root[c] * (u[r * d + j] * shrink[r]) * tmp[r];
                }
            }
        }
        if !solve(&mut mat, &mut rhs) {
            return Err(());
        }
        tmp.fill(0.);
        for i in 0..n {
            let c = b[i] as usize;
            tmp[a[i] as usize] += w[i * d + j] * root[c] * rhs[c];
        }
        for i in 0..n {
            let r = a[i] as usize;
            let c = b[i] as usize;
            let x = w[i * d + j];
            values[i] = values[i] - x * root[c] * rhs[c] + x * (u[r * d + j] * shrink[r]) * tmp[r];
        }
        *variance = 1. / (values.iter().sum::<f64>() + if regularize { 1. / q[j] } else { 0. });
        if !variance.is_finite() || *variance <= 0. {
            return Err(());
        }
        for x in values {
            *x *= *variance;
        }
        Ok(())
    };
    let result = if let Some(pool) = pool().filter(|_| n * d >= 8192) {
        pool.install(|| {
            output
                .par_chunks_mut(n)
                .zip(var.par_iter_mut())
                .enumerate()
                .try_for_each(run)
        })
    } else {
        output
            .chunks_mut(n)
            .zip(var.iter_mut())
            .enumerate()
            .try_for_each(run)
    };
    result.map_err(|_| invalid("ill-conditioned random effect system"))?;
    let weights = Array2::from_shape_vec((d, n), output)
        .unwrap()
        .reversed_axes();
    Ok((weights.into_pyarray(py), var.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crossed, m)?)?;
    Ok(())
}
