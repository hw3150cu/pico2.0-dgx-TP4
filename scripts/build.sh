#!/usr/bin/env bash
# Build the engine (C++20 + CUDA 13, sm_121a) and the front end (Rust) on rank 0, and check the ring.
#
#   scripts/build.sh            engine -> engine/build, front end -> frontend/target/release/dsfront
#   scripts/build.sh check      ring + collectives test on all four boxes (~1 min; needs the fabric and
#                               GPUs to itself, so stop any other inference server first)
#
# Environment: NVCC (default: nvcc on PATH, else /usr/local/cuda-13.0/bin/nvcc), JOBS (default 6),
# FLEET (for check; default fleet/my.conf), FABRIC=ring|switch (for check; default ring).
# service.sh copies the binaries to ranks 1-3 when it starts, so only rank 0 builds.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$ROOT"
JOBS=${JOBS:-6}
export PATH="$HOME/.cargo/bin:$PATH"

case ${1:-build} in
build)
  NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda-13.0/bin/nvcc)}
  [ -x "$NVCC" ] || { echo "missing: nvcc (CUDA 13; set NVCC=/path/to/nvcc)"; exit 1; }
  command -v cmake >/dev/null || { echo "missing: cmake (>= 3.28)"; exit 1; }
  command -v cargo >/dev/null || { echo "missing: cargo (https://rustup.rs)"; exit 1; }
  [ -f /usr/include/infiniband/verbs.h ] || { echo "missing: libibverbs-dev (apt install libibverbs-dev)"; exit 1; }
  # the fixes this tree carries (PATCHES.md); a merge that drops one should fail loudly
  grep -q 'h >> 41' engine/model/sample.cu && grep -q 'h >> 41' engine/dspark/dspark.cu \
    || { echo "the pico#8 sampler fix is missing (engine/model/sample.cu, engine/dspark/dspark.cu)"; exit 1; }

  echo "== engine (cmake, sm_121a, $NVCC)"
  cmake -S engine -B engine/build -DCMAKE_CUDA_COMPILER="$NVCC" >/dev/null
  cmake --build engine/build -j"$JOBS"
  echo "== front end (cargo)"
  (cd frontend && cargo build --release -j"$JOBS")
  echo "== OK: engine/build/server/dsgb10_rank, frontend/target/release/dsfront"
  echo "   next: scripts/provision.sh, then scripts/build.sh check, then scripts/start.sh serve"
  ;;

check)
  export FLEET=${FLEET:-$ROOT/fleet/my.conf}
  [ -f "$FLEET" ] || { echo "no fleet file $FLEET (copy fleet/switch.example.conf or fleet/homelab.conf)"; exit 1; }
  if ss -tln 2>/dev/null | grep -q ':8888 '; then echo "port 8888 is in use: stop the server first"; exit 1; fi
  direct=()
  [ "${FABRIC:-ring}" = switch ] && direct=(--direct 2)  # every rank one hop from every other
  echo "== ring + collectives (each rank prints passed)"
  engine/server/ring.sh engine/comm/run4.sh engine/build/comm/ring_test "${direct[@]}"
  ;;

*) echo "usage: $0 [build|check]" >&2; exit 2 ;;
esac
