use crate::{invalid, pool};
use pyo3::prelude::*;
use rayon::prelude::*;

fn word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}
#[pyfunction]
fn tokens(text: &str) -> PyResult<Vec<&str>> {
    if !text.is_ascii() {
        return Err(invalid("use Python Unicode tokenization"));
    }
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        if word(bytes[i]) {
            i += 1;
            while i < bytes.len() && word(bytes[i]) {
                i += 1;
            }
            if i + 1 < bytes.len() && matches!(bytes[i], b'\'' | b'-') && word(bytes[i + 1]) {
                i += 1;
                while i < bytes.len() && word(bytes[i]) {
                    i += 1;
                }
            }
        } else {
            i += 1;
            if matches!(bytes[start],9..=13 | 28..=32) {
                continue;
            }
        }
        out.push(&text[start..i]);
    }
    Ok(out)
}

struct Run {
    size: usize,
    first: u8,
    counts: Option<Box<[usize; 26]>>,
}
impl Run {
    fn new(s: &[u8]) -> Self {
        let counts = if s.len() > 1 {
            let mut c = Box::new([0usize; 26]);
            for b in s {
                c[(b.to_ascii_lowercase() - b'a') as usize] += 1;
            }
            Some(c)
        } else {
            None
        };
        Self {
            size: s.len(),
            first: s[0],
            counts,
        }
    }
    fn count(&self, b: u8) -> usize {
        match &self.counts {
            None => usize::from(self.first == b),
            Some(hist) => {
                if b.is_ascii_alphabetic()
                    && self.first.is_ascii_uppercase() == b.is_ascii_uppercase()
                {
                    hist[(b.to_ascii_lowercase() - b'a') as usize]
                } else {
                    0
                }
            }
        }
    }
    fn chance(&self, other: &Self) -> f64 {
        if self.size == 1 {
            return other.count(self.first) as f64 / other.size as f64;
        }
        if other.size == 1 {
            return self.count(other.first) as f64 / self.size as f64;
        }
        if self.first.is_ascii_uppercase() != other.first.is_ascii_uppercase() {
            return 0.;
        }
        let same = std::ptr::eq(self, other);
        let numerator = self
            .counts
            .as_ref()
            .unwrap()
            .iter()
            .zip(other.counts.as_ref().unwrap().iter())
            .map(|(&a, &b)| a as f64 * (b as f64 - if same { 1. } else { 0. }))
            .sum::<f64>();
        numerator / (self.size as f64 * (other.size - usize::from(same)) as f64)
    }
}

#[pyfunction]
fn byte_rates(raw: &[u8], lags: Vec<usize>) -> PyResult<Vec<(f64, f64)>> {
    if lags.contains(&0) {
        return Err(invalid("zero lag"));
    }
    let mut runs = vec![];
    let mut group = vec![0; raw.len()];
    let mut i = 0;
    while i < raw.len() {
        let b = raw[i];
        let mut j = i + 1;
        if b.is_ascii_alphabetic() {
            while j < raw.len()
                && raw[j].is_ascii_alphabetic()
                && raw[j].is_ascii_uppercase() == b.is_ascii_uppercase()
            {
                j += 1;
            }
        }
        group[i..j].fill(runs.len());
        runs.push(Run::new(&raw[i..j]));
        i = j;
    }
    let calc = |&lag: &usize| {
        let n = raw.len().saturating_sub(lag);
        if n == 0 {
            return (f64::NAN, f64::NAN);
        }
        let mut count = 0;
        let (mut total, mut error) = (0., 0.);
        let mut last = (usize::MAX, usize::MAX);
        let mut chance = 0.;
        for i in 0..n {
            count += usize::from(raw[i] == raw[i + lag]);
            let pair = (group[i], group[i + lag]);
            if last != pair {
                chance = runs[pair.0].chance(&runs[pair.1]);
                last = pair;
            }
            let next = total + chance;
            error += if total >= chance {
                (total - next) + chance
            } else {
                (chance - next) + total
            };
            total = next;
        }
        (count as f64 / n as f64, (total + error) / n as f64)
    };
    Ok(match pool() {
        Some(p) if raw.len() >= 65536 => p.install(|| lags.par_iter().map(calc).collect()),
        _ => lags.iter().map(calc).collect(),
    })
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tokens, m)?)?;
    m.add_function(wrap_pyfunction!(byte_rates, m)?)?;
    Ok(())
}
