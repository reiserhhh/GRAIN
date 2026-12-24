use crate::{invalid, pool};
use numpy::{ndarray::Array2, IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let k = v.len() / 2;
    let even = v.len().is_multiple_of(2);
    let (low, m, _) = v.select_nth_unstable_by(k, f64::total_cmp);
    if even {
        (*m + low.iter().copied().fold(f64::NEG_INFINITY, f64::max)) / 2.
    } else {
        *m
    }
}

// One independent history per coordinate. All derivatives restart at cell edges.
#[pyfunction]
fn descriptors<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'py, f64>,
    lengths: Vec<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (n, d) = (rows.shape()[0], rows.shape()[1]);
    if n < 2
        || d == 0
        || lengths.iter().any(|&m| m < 2)
        || lengths.iter().try_fold(0usize, |s, m| s.checked_add(*m)) != Some(n)
    {
        return Err(invalid("invalid dynamic path layout"));
    }
    let x = rows.as_slice()?;
    let count = (n - lengths.len()) as f64;
    let one = |j: usize| {
        let xs: Vec<_> = x.chunks_exact(d).map(|r| r[j]).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let vol = (xs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
        let mut slope = Vec::with_capacity(lengths.len());
        let mut change = Vec::new();
        let mut coarse = Vec::new();
        let (mut num, mut den, mut rough, mut start) = (0., 0., 0., 0);
        for &m in &lengths {
            let a = &xs[start..start + m];
            start += m;
            let mu = a.iter().sum::<f64>() / m as f64;
            let (mut dot, mut norm, mut cs, mut peak) = (0., 0., 0., 0f64);
            let (mut lag, mut mass, mut energy) = (0., 0., 0.);
            for (i, &v) in a.iter().enumerate() {
                let pos = if i + 1 == m {
                    1.
                } else {
                    i as f64 * (2. / (m - 1) as f64) - 1.
                };
                let z = v - mu;
                dot += z * pos;
                norm += pos * pos;
                if i + 1 < m {
                    lag += z * (a[i + 1] - mu);
                    mass += z * z;
                    energy += (v - a[i + 1]).powi(2);
                    cs += z;
                    peak = peak.max(cs.abs() / (((i + 1) * (m - i - 1)) as f64 / m as f64).sqrt());
                }
            }
            num += lag;
            den += mass;
            rough += energy;
            slope.push(dot / norm);
            if m >= 4 {
                change.push(peak);
                let pairs = a.as_chunks::<2>().0.iter().map(|p| (p[0] + p[1]) * 0.5);
                let avg = pairs.clone().sum::<f64>() / (m / 2) as f64;
                coarse.push(pairs.map(|v| (v - avg).powi(2)).sum::<f64>() / (m / 2 - 1) as f64);
            }
        }
        [
            vol,
            if den > 1e-12 {
                count / (count + 10.) * (num / den)
            } else {
                0.
            },
            (rough / count).sqrt(),
            median(&mut slope),
            median(&mut change),
            if vol > 1e-12 {
                median(&mut coarse) / (vol * vol)
            } else {
                f64::NAN
            },
        ]
    };
    let data: Vec<_> = match pool() {
        Some(p) if d > 1 && x.len() >= 8192 => {
            p.install(|| (0..d).into_par_iter().map(one).collect())
        }
        _ => (0..d).map(one).collect(),
    };
    Ok(Array2::from_shape_fn((6, d), |(i, j)| data[j][i]).into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(descriptors, m)?)?;
    Ok(())
}
