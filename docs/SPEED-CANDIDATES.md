# Speed candidates: decode and prefill, without changing outputs

A list to review before more engine work: what has been tried (here and upstream) and what is left, with the
evidence and the size of each. Nothing here changes the engine yet.

**The rule.** A candidate ships only if outputs stay bit-identical: the same greedy tokens for the same prompts
(alone, 4 at once, 8 at once, seeded sampling at T=0.8: the consistency test), so the quality suite cannot move.
The quality pilot (the categories under 100 %: MMLU-Pro and tracking) runs as a check anyway. Re-routed experts
(`DSGB10_OEA`), relaxed acceptance and anything else that changes tokens are out.

**The bench.** Four DGX Spark (GB10), switched fabric, DeepSeek-V4.1-Flash-1214, `scripts/start.sh` defaults;
sparkDash decode (aggregate tok/s at 1-16 streams, greedy, 2,048 tokens a stream) and cold prefill (8K-256K).

Where it stands (README, Measured):

| | c1 | c2 | c4 | c8 | c16 | prefill 8K | prefill 256K |
|---|---|---|---|---|---|---|---|
| tok/s | 105.4 | 144.7 | 195.0 | 254.8 | 348.9 | 11,941 | 11,590 |

## Where the time goes

**Decode** is bound by memory bandwidth: a step reads the dense weights, the union of the experts its rows route
to, the drafter and the KV it attends to. The kernels read raw weights at 248-258 GB/s (upstream's stack5) on a
part whose DRAM peaks at 273 GB/s, so a kernel-only lever has at most a few per cent left. Multi-stream decode
gains come from scheduling (rows per step, drafts per row), not from faster GEMVs.

**Prefill** of a 16K-row chunk takes about 1.4 s here (256K: 22.7 s for 16 chunks), so about 70 ms for each of
the 20 encoder layers (CED: the decoder layers run over the last 128 tokens only). Upstream's nsys of an 8K-row
chunk on its build ([upstream docs/engine.md](https://github.com/Picom-code/pico-dgx-ds4), "What remains for
prefill"), 42.9 ms a layer:

| part | ms a layer at 8K rows |
|---|---|
| attention side | 14.2: all-gather 1.33 (waited), wq_b 1.15, `sparse_attn_p` 4.79, wo_a 1.80, wo_b 2.59 (0.8 of it waiting for the all-to-all), sum4 0.50, boundary 1.31 |
| FFN | 26.8: router 0.33, all-gather 1.98 (waited), shared expert 1.26, bucketing 0.19, routed up 8.45, **down and combine-reduce-scatter 13.2**, boundary 1.34 |

At 16K rows upstream measured the down and combine-reduce-scatter chain at **21.6 ms a layer**, with the main
stream waiting 6.6 ms for its last link. The chain is bound by DRAM, not by the wire: each layer writes the six
experts' bf16 outputs for every row and reads them back for the combine (about 2.5 GB a layer at 8K rows).
This tree's kernels at 16K rows, one GB10 (`bench_kernels prefill`, production down tiles, uniform routing):
routed up 12.2 ms (9.7 with `DSGB10_UPV=53`), routed down 7.5 ms, shared expert 2.2 ms.

## Tried

| Candidate | Result | Status |
|---|---|---|
| Prefill MoE up kernel `k_moe_up5` (`DSGB10_UPV=53`, PATCHES #12) | up 11.4 -> 9.7 ms a layer at 16K rows; prefill +1.8 to +3.1 %; bit-identical | default |
| 16K-row prefill chunks instead of 8K (#13) | 64K ingestion +4.6 % | default |
| 32K-row chunks | tried in an earlier round on 1017, not adopted; the numbers were not kept | not used |
| Draft settings on a switched fleet: `DSGB10_DRAFT1=4`, `DSGB10_GCOUPLE=0.55` (#13) | tuned on 1017 | default |
| 16 slots (#25) | c16 221.8 -> 348.9 (+57 %), c1-c8 unchanged | default |
| Exact wide steps: no `DSGB10_EXACT_SOLO` (#25) | c8 252.3 -> 254.8; 8 at once now identical to alone | default |
| `DSGB10_WIDE=0` (no wide steps) | c8 252.3 -> 236.3 (−6 %) | not used |
| `ENGRAM_PREFAULT=1` (#24, upstream #55) | two runs: c4 −2.0 / −6.6 %, c8 −2.7 / −1.7 %; session store 12.00 -> 9.22 GiB | opt-in |
| Confidence gate, 1017-fitted, on 1214 | c1 on 100.2-106.8, off 105.6-105.7; upstream's own gain when fitted: +0.9 to +1.1 % at one stream only | off |
| DSpark accept split, overlapped (#10, `DSGB10_ACC_OVR=1`) | neutral | off |
| dsfront `-C target-cpu=native` | tokenizer 21.4-22.2 vs 21.3-22.5 M tok/s (noise); 12 ms of a 22.7 s 256K prefill | not used |
| Upstream: coded dense FP8 weights decoded in the GEMV (stack5 A) | par, −6 % to +6 % | not built upstream |
| Upstream: 4-bit drafter body (stack5 C) | drafts worse after post-hoc and fine-tuned quantisation | not built upstream |
| Upstream: carryover drafting; vocabulary shortlist for the drafter's head | realised ~0 with the gate; +0.3 % simulated | not built upstream |
| Upstream: two prefill chunks in flight (a wavefront) | 0.93 of the time at 8K rows, 1.09 at 4K; the two sides compete for SMs and DRAM | probed, not built upstream |
| Upstream: relaxed acceptance (c1fast) | faster, changes tokens | removed upstream; out by the rule |

## Left to try

| # | Candidate | Phase | Evidence | Expected | Effort | Verification |
|---|---|---|---|---|---|---|
| P1 | **MoE down and combine-reduce-scatter**: cut the bf16 outputs' DRAM round trip and the main stream's wait for the last column group, keeping every sum's order (the down GEMM's K order, the combine's ascending expert order, rank order in the reduce-scatter) | prefill | 21.6 ms a layer at 16K rows, 6.6 ms of it waited (upstream nsys); the chain is DRAM-bound | +5 to +10 % if the chain gets to ~14 ms; the design is not proven yet | high: a new kernel or kernel pair | `test_kernels` / `bench_kernels` bitwise against `k_moe_down_g` + `moe_combine_rs`; then the fleet round |
| P2 | **Down kernel compute**: `k_moe_down_g` runs at 77 TFLOPS against up5's 120 (the up kernel's 4-stage weight ring) | prefill | 7.5 ms a layer at 16K rows (580 GFLOP) | ~+4 % alone (7.5 -> ~4.8 ms); part of P1's gain if built together | medium-high | as P1 |
| P3 | **Column groups**: a smaller first group starts the reduce-scatter chain earlier | prefill | upstream's model: −0.45 ms a layer at 8K rows | ~+1 % | low | bitwise (same sums), fleet round |
| P4 | **Three small overlaps**: own-row work under the two waited all-gathers; wo_a and its all-to-all in two halves of rows; `hc_boundary_p` at 67 % of DRAM bandwidth | prefill | ~2 ms a layer at 8K rows (upstream) | +2 to +3 % | medium | bitwise, fleet round |
| D1 | **Wide-step cost model at 9-16 streams**: `DSGB10_WIDE_COST` was fitted for up to 8 streams; at 16 streams, 64 rows a step leave 3 drafts a stream | decode c9-c16 | c16 348.9 tok/s with the 8-stream fit | unknown, a sweep decides | low: settings only | consistency test, decode c8 / c16 |
| D2 | **Draft settings on 1214**: `DSGB10_DRAFT1`, `DSGB10_DRAFT_MAX`, `DSGB10_DRAFT_DYN`, `DSGB10_GCOUPLE` were tuned on 1017; the drafter (DSpark, the MTP layers) is part of the checkpoint, so 1214 brings its own | decode c1-c8 | its acceptance on 1214 not measured | 0 to +3 %, a sweep decides | low: settings only | consistency test, decode c1-c8 |

Not listed: the confidence gate refit (at most about +1 % at one stream, nothing at 2+), faster decode GEMVs (a few
per cent of headroom at most, and the coded-weight attempt was par), and anything that changes tokens.

## Plan: measure once, then build

1. **Profile this build once** (prefill): an NVTX build (`-DDSGB10_NVTX=ON`), one 64K cold prefill at 16K-row
   chunks under `engine/server/run4.sh` with rank 0 under nsys (`WRAP=...`). About 15 minutes with the service
   stopped. Output: ms a layer for every part above, on this tree's kernels. It sizes P1-P4 here instead of
   from upstream's 8K build, and settles which to build.
2. **Sweep the settings** (decode, D1 and D2) in one session: each configuration one restart and one decode run
   (about 3 minutes), the consistency test on the best ones.
3. **Build the top prefill lever** offline and check it bitwise on one box (`test_kernels`, `bench_kernels`), with
   no fleet runs while iterating.
4. **One fleet round** for everything that passed: decode c1-c16, prefill 8K-256K, the consistency test, the
   quality pilot. Results into README, Measured.
