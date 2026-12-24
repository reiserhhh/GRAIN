//! CPU kernels for GRAIN. Parallelize independent records, never the order
//! of a reduction inside one record.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::OnceLock;
mod group;
mod liquid;
mod path;
mod solver;
mod text;
mod vector;

fn invalid(s: &str) -> PyErr {
    PyValueError::new_err(s.to_owned())
}
static POOL: OnceLock<(u32, Option<ThreadPool>)> = OnceLock::new();
fn pool() -> Option<&'static ThreadPool> {
    let (pid, workers) = POOL.get_or_init(|| {
        let n = std::env::var("GRAIN_NUM_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map_or(1, usize::from)
                    .min(8)
            });
        let pool = if n <= 1 {
            None
        } else {
            ThreadPoolBuilder::new().num_threads(n.min(64)).build().ok()
        };
        (std::process::id(), pool)
    });
    // An inherited Rayon pool has no worker threads after fork.
    if *pid == std::process::id() {
        workers.as_ref()
    } else {
        None
    }
}

#[pyfunction]
fn info() -> (&'static str, usize, bool, bool, bool) {
    (
        std::env::consts::ARCH,
        pool().map_or(1, ThreadPool::current_num_threads),
        cfg!(target_feature = "neon"),
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "fma"),
    )
}

#[pymodule]
fn grain_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API_VERSION", 1)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    group::register(m)?;
    solver::register(m)?;
    text::register(m)?;
    vector::register(m)?;
    liquid::register(m)?;
    path::register(m)?;
    Ok(())
}
