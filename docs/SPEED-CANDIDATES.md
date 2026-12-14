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

Revised after the review of PR #2: four knobs the engine already has come first, P3 moves ahead of P1 and P2,
and P1 and P2 wait for this build's profile.

### Knobs already in the engine (no new kernel; each keeps the bits)

| # | Knob | Phase | Why | What to run |
|---|---|---|---|---|
| K1 | `DSGB10_PF_RSB=CB,RB,AB`: blocks of the combine-reduce-scatter (default 32), of a fused chunk's reduce-scatter (8) and of wo_a's all-to-all (8) | prefill | the combine-reduce-scatter runs 32 blocks of 256 threads on the comm stream beside the next column group's down kernel on a 48-SM GPU: it may hold SMs the down kernel needs while it waits for the wire | CB = 8, 12, 16, 24 (and 32) at 64K and 256K cold prefill. AB was parsed but not used (the all-to-all took `kRsBlocks`); wired here, default unchanged |
| K2 | `DSGB10_WIDE_EXACT_GQ=0,2,4`: the exact wide body's MoE row groups a pass | decode c9-c16 | since #25 every wide step runs the exact body; c16 was 359.7 with 16 slots alone and 348.9 with the exact body (−3 %, one run each) | GQ = 2 and 4, decode c8 / c16, consistency test |
| K3 | `DSGB10_AR_BULK=F,A`: rows from which the FFN and attention all-reduces run as the bulk chain (default 17,17: wide steps only; needs `DSGB10_WIDE_AR`, set) | decode c2-c8 | on the switched fabric (`RING_DIRECT=2`) the bulk chain may pay off for 9-16-row steps too; the same sums in the same order (`ops.h`) | 9,9 and 12,12, decode c2 / c4 / c8, consistency test |
| K4 | `k_moe_down_g`'s 9-step weight ring (`k_moe_down_g<9>`, compiled, not reachable before) | prefill | how much of P2 a deeper weight ring alone gives | `DSGB10_PF_TUNE=hc,small,down,dring=9` (the `dring` item is added here): `bench_kernels` at 16K rows, then prefill |

### New work

| # | Candidate | Phase | Evidence | Expected | Effort | Verification |
|---|---|---|---|---|---|---|
| P3 | **Uneven column groups**: today 4 x 1280 columns, so the first group's down (25 % of the down work) runs before any combine-reduce-scatter starts. For example 512 / 1536 / 1536 / 1536 (multiples of 128, still 4 passes over the h rows): 10 % before the chain starts. Or 512 / 1280 / 1280 / 1280 / 768 to shorten both ends, for one more pass over h (56 MB) | prefill | at 16K rows the first group's down is ~1.9 ms before the chain starts, and the main stream waits 6.6 ms for the last link (upstream nsys) | +1.5 to +2.5 % (~1.1 ms a layer), sized by the profile: shrink the first group if the chain is the critical path, the last one if the down is | low (~20 lines) | every column is summed alone, so the bits stay; consistency test, prefill |
| P4 | **Three small overlaps**: own-row work under the two waited all-gathers; wo_a and its all-to-all in two halves of rows; `hc_boundary_p` at 67 % of DRAM bandwidth | prefill | ~2 ms a layer at 8K rows (upstream) | +2 to +3 %; only the items the profile shows at 1 ms a layer or more | medium | bitwise, prefill |
| P1 | **Down and combine without the bf16 round trip**: at 16K rows the six experts' bf16 outputs (`dout`, 98,304 x 5,120) go to DRAM and back, 2.01 GB a layer. Fusing the combine into the down kernel cannot hold at 16K (a 128-column slice of `dout` is 25.1 MB, over the L2; 40 passes over the h rows are 2.26 GB; four 4K-row sub-chunks re-read w2 four times, 2.30 GB). A design that can: accumulate each row's fp32 sum for a 256-column slice in L2 (16.8 MB), 20 passes over h (1.13 GB): ~0.9 GB a layer less | prefill | down 1.81 GB + combine-reduce-scatter 1.89 GB = 3.70 GB a layer, ~15.7 ms at 236 GB/s; 6.6 ms waited at `rs_join` (upstream nsys) | +5 to +6 % (~3.5-4 ms a layer), if the sum stays in ascending expert order (the bits) without a stall on each row | high | bitwise against `k_moe_down_g` + `moe_combine_rs`; then the fleet round |
| P2 | **Down kernel compute** (77 TFLOPS against up5's 120) | prefill | 7.5 ms a layer at 16K rows on one GB10 | ~+1 % alone if the combine-reduce-scatter chain is the critical path (only the first group's down is exposed); up to ~+4 % only if the profile shows the down on it. K4 first | medium-high | bitwise, prefill |
| D1 | **Wide-step cost model refit**: `DSGB10_WIDE_COST=24,2.2,57,1.1` was fitted on the plain wide body; since #25 every wide step runs the exact body (`DSGB10_WIDE_EXACT=95`). Fit its four numbers to measured GPU ms by rows (R = 1..64) instead of sweeping blind; with K2 and `DSGB10_WIDE_SMIN` | decode c4-c16 | `kMaxRows = 64` caps c16 at 3 drafts a stream whatever the model, so the fit tunes which bucket a step takes | unknown; the fit and one decode run decide | low (settings) | consistency test, decode c4 / c8 / c16 |
| D2 | **Draft settings on 1214**: `DSGB10_DRAFT1`, `DSGB10_DRAFT_MAX`, `DSGB10_DRAFT_DYN` swept greedy (T = 0, as sparkDash decodes); `DSGB10_GCOUPLE` acts only on sampled requests (the Gumbel path, `DSGB10_GSAMPLE=1`), so it is swept apart, at T = 1.0, top_p 1.0 | decode c1-c8 | tuned on 1017; the drafter is part of the checkpoint, and 1214 brings its own | 0 to +3 % | low (settings) | consistency test, decode c1-c8 (greedy) and sampled |

Not listed: the confidence gate refit (at most about +1 % at one stream, nothing at 2+), faster decode GEMVs (a few
per cent of headroom at most, and the coded-weight attempt was par), and anything that changes tokens.

## Step 1 results (profile and prefill knobs, this build)

Rank 0, nsys over one cold prompt of 83,985 tokens (code and docs; 5 chunks of 16,384 rows and one of 2,065),
the NVTX build of this branch with the served settings; the 100 encoder layers of the 16K-row chunks. Kernels
are counted per layer from the NVTX range they were launched in (`engine/server/tools/prefill_layers.py`, which also says how the capture was made).

**A layer takes 67.0 ms** (median; 61.4-123.2). The FFN is 41.0 ms of it:

| FFN part | ms a layer |
|---|---|
| from the FFN's start to the end of the up kernel (router, the waited all-gather, shared expert, bucketing, `k_moe_up5` 10.7) | 17.0 |
| down, column group 0, before any combine-reduce-scatter | 2.1 |
| downs of groups 1-3, beside the chain | 11.1 |
| **combine-reduce-scatter chain** (4 x `k_moe_combine_rs` on the comm stream), first start to last end | **19.4**, busy 19.4: no gaps |
| of it after the last down has ended: the main stream waits at `rs_join` | **8.5** |
| after the chain to the FFN's end | 2.7 |

So the chain is the FFN's critical path, and the downs finish 8.5 ms before it does. Other kernels a layer: the
attention kernel 9.3 ms, the FP8 GEMMs 7.8, two all-gathers 2.5 each (5.8 a layer with the waits; the MoE input's
alone moves ~65 MB into each rank, ~1.3 ms on two 200G rails), two `hc_boundary_kernel` 2.6 each (5.3), wo_a 3.4,
the all-to-all 1.6 (comm stream).

**K1, `DSGB10_PF_RSB=CB,8,8`** (cold prefill tok/s, the mean of two prompts; the default 32 measured three times,
11,071-11,116):

| CB | 8 | 12 | 16 | 24 | **32** | 40 | 48 |
|---|---|---|---|---|---|---|---|
| vs 32 | −5.6 % | −2.4 % | −1.1 % | −0.2 % | 0 | −0.2 % | −0.4 % |

Fewer blocks slow the chain; more do not speed it up: it is bound by DRAM, not by its blocks or SMs. The default
stays.

**K4, `dring=9`:** −1.8 % (10,884 and 10,888 tok/s). Not used.

**What this changes:**

- **P1 is the lever.** The chain is 29 % of a layer and on the critical path. If it took only as long as the
  downs beside it, a layer would be 8.5 ms shorter (+13 % prefill), the ceiling. The fp32-in-L2 design moves
  ~0.9 GB less of the ~3.7 GB the down and the chain move a layer: about +5 to +8 %.
- **P2 alone is worth ~0:** the downs already have 8.5 ms of slack beside the chain. Only with P1.
- **P3:** group 0's down (2.1 ms) runs before the chain starts; a 512-column first group (~0.9 ms) starts it
  ~1.3 ms earlier: about +2 %.
- **P4, sized:** the two all-gathers, 5.8 ms a layer against ~2 ms of wire time, up to about +5 % if own-row work
  hides them; `hc_boundary_kernel`, 5.3 ms a layer, about +2 to +3 % at 85 % of DRAM bandwidth.
- K1 and K4: nothing.

## Plan: measure once, then build

1. **Done (above).** **Profile and sweep prefill (about 15 minutes with the service stopped, approved in the review).** An NVTX build
   (`-DDSGB10_NVTX=ON`); one 64K cold prefill at 16K-row chunks under `engine/server/run4.sh` with rank 0 under
   nsys (`WRAP=...`), for ms a layer of every part, the gaps on the comm stream (`p.cs`) between the column groups'
   combine-reduce-scatters included. In the same window: K1 (CB = 8, 12, 16, 24) on a 64K prefill each. Offline,
   no fleet: K4 (`dring=9`) in `bench_kernels` at 16K rows.
2. **Decode sweep, one session (D1, D2, K2, K3).** GPU ms by rows with the exact wide body, and a `DSGB10_WIDE_COST`
   fit from them; then each candidate one restart and one decode run (about 3 minutes): the fit, GQ = 2 / 4,
   AR_BULK = 9,9 / 12,12, and the draft settings at T = 0; `DSGB10_GCOUPLE` at T = 1.0. The consistency test on
   the best.
3. **Cheap prefill first.** P3 (column groups sized from the profile), the best K1, and the P4 items the profile
   shows at 1 ms a layer or more.
4. **P1 and P2 only if worth it.** Build them only if, after step 3, the down and combine-reduce-scatter chain
   still leaves 4-5 ms a layer to win; offline, checked bitwise on one box.
5. **One fleet round** for everything that passed: decode c1-c16, prefill 8K-256K, the consistency test, the
   quality pilot (MMLU-Pro, tracking). Results into README, Measured.
