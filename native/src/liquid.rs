//! Frozen GRAIN 24-state LTC reader. The trained wiring, masks, six
//! conductance steps and eight motor outputs come from the Python reader.
use crate::{invalid, pool};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;

const H: usize = 24;
type State = [f32; H];
struct Edge {
    i: usize,
    j: usize,
    conductance: f32,
    mu: f32,
    slope: f32,
    rev: f32,
}
struct Cell {
    leak: Vec<f32>,
    rest: Vec<f32>,
    cm: Vec<f32>,
    sensory: Vec<Edge>,
    latent: Vec<Edge>,
    gain: Vec<f32>,
    bias: Vec<f32>,
    motor: Vec<f32>,
    offset: Vec<f32>,
    head: Vec<f32>,
    intercept: Vec<f32>,
}
fn positive(x: f32) -> f32 {
    if x > 20. {
        x
    } else {
        x.exp().ln_1p()
    }
}
fn load(mut params: HashMap<String, Vec<f32>>, d: usize) -> PyResult<Cell> {
    let mut get = |key: &str, len: usize| {
        params
            .remove(key)
            .filter(|a| a.len() == len && a.iter().all(|x| x.is_finite()))
            .ok_or_else(|| invalid(&format!("invalid frozen parameter: {key}")))
    };
    let mut edges = |prefix: &str, n: usize| -> PyResult<Vec<Edge>> {
        let mut matrix = |s: &str| get(&format!("cell.{prefix}{s}"), n * H);
        let mask = matrix("sparsity_mask")?;
        let w = matrix("w")?;
        let mu = matrix("mu")?;
        let sigma = matrix("sigma")?;
        let rev = matrix("erev")?;
        Ok((0..n * H)
            .filter(|&i| mask[i] != 0.)
            .map(|i| Edge {
                i: i / H,
                j: i % H,
                conductance: mask[i] * positive(w[i]),
                mu: mu[i],
                slope: sigma[i],
                rev: rev[i],
            })
            .collect())
    };
    let cell = Cell {
        latent: edges("", H)?,
        sensory: edges("sensory_", d + 1)?,
        leak: get("cell.gleak", H)?.into_iter().map(positive).collect(),
        rest: get("cell.vleak", H)?,
        cm: get("cell.cm", H)?
            .into_iter()
            .map(|v| positive(v) / (1. / 6.))
            .collect(),
        gain: get("cell.input_w", d + 1)?,
        bias: get("cell.input_b", d + 1)?,
        motor: get("cell.output_w", 8)?,
        offset: get("cell.output_b", 8)?,
        head: get("head.weight", d * 8)?,
        intercept: get("head.bias", d)?,
    };
    if !params.is_empty() {
        return Err(invalid("unknown weights in frozen reader"));
    }
    Ok(cell)
}
fn currents(edges: &[Edge], x: &[f32]) -> (State, State) {
    let (mut num, mut den) = ([0.; H], [0.; H]);
    for e in edges {
        let rate = e.conductance * (1. / (1. + (-e.slope * (x[e.i] - e.mu)).exp()));
        num[e.j] += rate * e.rev;
        den[e.j] += rate;
    }
    (num, den)
}
impl Cell {
    fn step(&self, h: &mut State, sense: &(State, State), out: &mut [f32]) {
        for _ in 0..6 {
            let (a, b) = currents(&self.latent, h);
            for j in 0..H {
                let num = self.cm[j] * h[j] + self.leak[j] * self.rest[j] + (a[j] + sense.0[j]);
                h[j] = num / (self.cm[j] + self.leak[j] + (b[j] + sense.1[j]) + 1e-8);
            }
        }
        let mut y = [0.; 8];
        for j in 0..8 {
            y[j] = h[j] * self.motor[j] + self.offset[j];
        }
        for (i, v) in out.iter_mut().enumerate() {
            *v = self.head[8 * i..8 * i + 8]
                .iter()
                .zip(y)
                .map(|(w, a)| w * a)
                .sum::<f32>()
                + self.intercept[i];
        }
        let max = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.;
        for x in out.iter_mut() {
            *x = (*x - max).exp();
            total += *x;
        }
        for x in out {
            *x /= total;
        }
    }
    fn trace(&self, x: &[f32]) -> Vec<f32> {
        let d = self.intercept.len();
        let n = x.len() / d;
        let missing = currents(&self.sensory, &self.bias);
        let inputs: Vec<_> = x
            .chunks_exact(d)
            .map(|r| {
                let v: Vec<_> = r
                    .iter()
                    .copied()
                    .chain([1.])
                    .enumerate()
                    .map(|(j, a)| a * self.gain[j] + self.bias[j])
                    .collect();
                currents(&self.sensory, &v)
            })
            .collect();
        let mut result = vec![0.; (3 * n + 2 + n * n) * d];
        let (real, rest) = result.split_at_mut(n * d);
        let (reset, rest) = rest.split_at_mut(n * d);
        let (empty, rest) = rest.split_at_mut(n * d);
        let (reversed, rest) = rest.split_at_mut(d);
        let (swapped, effects) = rest.split_at_mut(d);
        let (mut actual, mut zero, mut reverse, mut swap) = ([0.; H], [0.; H], [0.; H], [0.; H]);
        let mut before = Vec::with_capacity(n);
        for j in 0..n {
            before.push(actual);
            let k = j * d..(j + 1) * d;
            self.step(&mut actual, &inputs[j], &mut real[k.clone()]);
            self.step(&mut [0.; H], &inputs[j], &mut reset[k.clone()]);
            self.step(&mut zero, &missing, &mut empty[k]);
            self.step(&mut reverse, &inputs[n - 1 - j], reversed);
            if n >= 4 {
                self.step(
                    &mut swap,
                    &inputs[match j {
                        1 => 2,
                        2 => 1,
                        _ => j,
                    }],
                    swapped,
                );
            }
        }
        // Each intervention starts at its exact unchanged prefix state.
        // No n-by-n hidden-state tensor is materialized.
        let one = |(cut, row): (usize, &mut [f32])| {
            let mut h = before[cut];
            for (j, input) in inputs.iter().enumerate().skip(cut) {
                let k = j * d..(j + 1) * d;
                self.step(
                    &mut h,
                    if j == cut { &missing } else { input },
                    &mut row[k.clone()],
                );
                for q in k {
                    row[q] = real[q] - row[q];
                }
            }
        };
        if let Some(p) = pool().filter(|_| n >= 24) {
            p.install(|| effects.par_chunks_mut(n * d).enumerate().for_each(one));
        } else {
            effects.chunks_mut(n * d).enumerate().for_each(one);
        }
        result
    }
}

#[pyfunction]
fn ltc<'py>(
    py: Python<'py>,
    weights: HashMap<String, Vec<f32>>,
    paths: Vec<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Vec<Bound<'py, PyArray1<f32>>>> {
    let d = paths.first().ok_or_else(|| invalid("empty paths"))?.shape()[1];
    let mut data = Vec::with_capacity(paths.len());
    for path in &paths {
        let n = path.shape()[0];
        if n == 0
            || d == 0
            || path.shape()[1] != d
            || n.checked_mul(n)
                .and_then(|k| k.checked_add(3 * n + 2))
                .and_then(|k| k.checked_mul(d))
                .is_none_or(|k| k > isize::MAX as usize / 4)
        {
            return Err(invalid("invalid trace geometry"));
        }
        data.push(path.as_slice()?);
    }
    let cell = load(weights, d)?;
    let results: Vec<_> = match pool() {
        Some(p) if data.len() > 1 => p.install(|| data.par_iter().map(|v| cell.trace(v)).collect()),
        _ => data.iter().map(|v| cell.trace(v)).collect(),
    };
    if !results.iter().flatten().all(|x| x.is_finite()) {
        return Err(invalid("unstable liquid trace"));
    }
    Ok(results.into_iter().map(|v| v.into_pyarray(py)).collect())
}

#[pyfunction]
fn mobius<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
    initial: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (n, d) = (initial.shape()[0], initial.shape()[1]);
    let size = matrix.shape()[1];
    if d == 0 || size == 0 || matrix.shape()[0] != n || !size.is_multiple_of(4 * d) {
        return Err(invalid("invalid chart sequence"));
    }
    let (m, x) = (matrix.as_slice()?, initial.as_slice()?);
    let mut out = vec![0.; n * (size / 4)];
    let roll = |(j, path): (usize, &mut [f64])| {
        let mut state = x[j * d..j * d + d].to_vec();
        let values = &m[j * size..(j + 1) * size];
        for (row, step) in path.chunks_exact_mut(d).zip(values.chunks_exact(d * 4)) {
            for i in 0..d {
                let k = 4 * i;
                row[i] =
                    (step[k] * state[i] + step[k + 1]) / (step[k + 2] * state[i] + step[k + 3]);
            }
            state.copy_from_slice(row);
        }
    };
    if let Some(p) = pool().filter(|_| n > 1 && n * size >= 1048576) {
        p.install(|| out.par_chunks_mut(size / 4).enumerate().for_each(roll));
    } else {
        out.chunks_mut(size / 4).enumerate().for_each(roll);
    }
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ltc, m)?)?;
    m.add_function(wrap_pyfunction!(mobius, m)?)?;
    Ok(())
}
