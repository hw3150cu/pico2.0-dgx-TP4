# Changes against upstream

Base: [Picom-code/pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4) v2.0 (`22a39ac`), directory
`ds41f-4xgx10-switchless/`. Every change below is output-lossless unless it says otherwise.

| # | Change | Files | Origin |
|---|---|---|---|
| 1 | **Sampler fix:** the uniform behind the Gumbel noise used 24 bits and could round to exactly 1.0, making the noise +inf and picking a uniformly random token on about 0.77 % of sampled steps (temperature > 0). Now 23 bits, always below 1. Draft and target keep the same expression, so their noise stays coupled. Greedy decoding is unaffected. | `engine/model/sample.cu`, `engine/dspark/dspark.cu` | upstream issue #8 (reported by calvarado2004); PR #40 (ajclark) is an equivalent fix, still open |
| 2 | **END_EARLY:** with `DSGB10_END_EARLY=1`, a request that finishes inside a batched run gets its DONE at once instead of when the whole run returns; a short reply next to a long one no longer waits for it. | `engine/server/serve.cpp` | upstream main `922dddb` (v2.8), after v2.0 |
| 3 | **Session table limits:** `--table-sessions N` and `--table-tokens N` for dsfront (were fixed at 256 sessions / 16M ids). `scripts/start.sh` uses 1024 / 32M. | `frontend/src/main.rs`, `frontend/src/server.rs` | upstream PR #36 (cawilliamson), open |
| 4 | **RoCE GID by address:** the ring finds a link's RoCE v2 GID by its IPv4 address when `GID_INDEX` holds something else, instead of refusing to start. | `engine/comm/ring.cpp` (+ comments in `fleet/homelab.conf`) | upstream PR #10 (SvangenStudios), open |
| 5 | **`GET /metrics`:** Prometheus counters (requests running/waiting, generated, prompt and cached tokens, TTFT and prefill time) under the `tensorfold:` names that sparkDash reads. | `frontend/src/server.rs`, `frontend/src/gate.rs` | ported from upstream PR #20 / #12 (100menotu001), open |
| 6 | **CPU pinning overrides:** `DSGB10_PROXY_CPU`, `DSGB10_ENGRAM_CPU`, `DSGB10_MAIN_CPU` override the cores the always-spinning threads use (defaults unchanged: 5, 9, 15). `scripts/start.sh` moves the ring proxy and Engram reader to efficiency cores 2 and 3. | `engine/server/main.cpp` | this tree. Measured 2026-11-24 (A/B/A, 8-minute 4-stream load): CPU zones 3–14 °C cooler per box, decode unchanged, cold prefill about −1 % |
| 7 | **Keyless loopback serving:** `DSGB10_KEYLESS=1` starts dsfront without `--api-key-file`, and is refused unless every listen address is 127.x. | `engine/server/service.sh` | this tree |
| 8 | **Setup scripts:** `scripts/build.sh`, `scripts/provision.sh`, `scripts/start.sh`, and `fleet/switch.example.conf` for switched (not cabled-ring) fabrics. | `scripts/`, `fleet/` | this tree |
| 9 | **Ring clock guard:** a bounded wait in the ring's clock handshake. | `engine/comm/ring.cpp` | this tree. Bitwise-identical outputs, decode within 0.2 % |
| 10 | **DSpark accept split:** `accept()` split into a verdict-free projection and a verdict-dependent commit; an opt-in overlap of the projection behind the last layer (`DSGB10_ACC_OVR=1`, default off: measured neutral). | `engine/dspark/dspark.{cu,h}`, `engine/model/{impl.h,model.cu,spec.cu}` | this tree. Default path is the original order; outputs bitwise-identical |
| 11 | **Prefill interleave:** `--interleave-pct N`, paused requests decode for N % of each full prefill chunk's time. `scripts/start.sh` passes 0 (off). | `engine/server/` | ported from upstream PR #38 (cawilliamson), open |
| 12 | **Faster prefill MoE up kernel:** `k_moe_up5` (4-stage weight ring, FP4 x FP8 MMA with in-register E2M1 expansion), used for routed up projections of 8,192 rows or more when `DSGB10_UPV=53` (`DSGB10_UPV_M` sets the row threshold). Same arithmetic in the same order as `k_moe_up_p`. Kernel 11.4 -> 9.7 ms per layer at 16K rows, 22.0 -> 17.6 ms at 32K; prefill +1.8 % to +3.1 %; decode unchanged. `engine/kernels/tests/upbench.cu` checks byte equality. | `engine/kernels/{prefill.cu,common.cuh,dsk.h,CMakeLists.txt,tests/upbench.cu}` | this tree. upbench byte-identical to `k_moe_up_p` on 3 seeds at 128 to 32,768 rows; engine A/B: 12 probes and 22K-158K prompts identical |
| 13 | **Serving settings** in `scripts/start.sh`: 16K-row prefill chunks (`--prefill-rows 16384 --snap-every 2048`; snapshots are prefix-reuse metadata only), `DSGB10_DRAFT1=4`, `DSGB10_GCOUPLE=0.55`. | `scripts/start.sh` | this tree. Chunks: outputs bitwise-identical, 64K ingestion +4.6 %. Draft settings: exactness verified, tuned on a switched fleet |

## Left out on purpose

- `DSGB10_OEA` from upstream's recommended settings: it re-routes experts and changes outputs.
- Upstream's docs, benchmarks, golden data, reference code, vision encoder and research tools
  (`docs/`, `bench/`, `golden/`, `ref/`, `tools/`, `micro/`): see the upstream repository.

## Checked

- Engine builds from this tree (CUDA 13.0, sm_121a); front end builds and passes `cargo test` (47/47).
- Fixes 1–6 have run in production on a four-Spark switched fleet since 2026-11-24/27. After fix 1, eight
  1,500-token replies at temperature 1.0 had 0 foreign-script runs in 12,000 tokens (37 before, in the
  issue reporter's test).
