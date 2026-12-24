#!/usr/bin/env bash
# Build only for this host, in the Python environment selected by the caller.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python}"
if [[ -n "${GRAIN_RUST_HOME:-}" ]]; then
    export CARGO_HOME="$GRAIN_RUST_HOME/cargo"
    export RUSTUP_HOME="$GRAIN_RUST_HOME/rustup"
    export PATH="$CARGO_HOME/bin:$PATH"
fi
"$python_bin" -c 'import sys,numpy; assert sys.prefix != sys.base_prefix, "activate the GRAIN virtual environment first"'
rustc -Vv
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/grain/native-dev/target}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export PYO3_PYTHON="$("$python_bin" -c 'import sys; print(sys.executable)')"
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
cargo metadata --locked --format-version 1 --manifest-path native/Cargo.toml >/dev/null
# CPU-specific wheels must not be reused from a different host's pip cache.
"$python_bin" -m pip install --disable-pip-version-check --no-deps --no-cache-dir --force-reinstall ./native
GRAIN_ENGINE=rust "$python_bin" -m grain_core.native
