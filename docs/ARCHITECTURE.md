# Architecture

pico 20261214 serves one model, DeepSeek-V4.1-Flash-1214 (or 1017, the same architecture), on exactly
four NVIDIA DGX Spark (GB10, sm_121a, 128 GB unified memory each) with tensor parallelism 4. Nothing in
the serving path is Python, PyTorch or NCCL: a C++20/CUDA engine runs on every box, a Rust front end runs
on rank 0, and the boxes talk over their own RDMA collectives. Narrowing the target this far is why the
code is small: about 43,000 non-blank lines of CUDA, C++ and Rust, against well over a million in a
general engine like vLLM.

Design numbers below come from upstream's design document (blaesus/dsgx10, `DESIGN.md`).

## The processes

```
 client (OpenAI API)
   │ HTTP :8888 (/v1/chat/completions, /v1/models, /health, /metrics)
   ▼
 dsfront ─────────────── rank 0 box ───────────────────────────────────────────┐
   │ render chat template, tokenise, match session, gate                     │
   │ Unix socket (protocol.rs <-> serve.cpp)                                 │
   ▼                                                                         │
 dsgb10_rank, rank 0: scheduler + 1/4 of the model ──── commands (cmd.cpp) ───┼──► ranks 1, 2, 3
   │                                                                         │    (same binary,
   └──────────── RDMA ring over both ConnectX-7 rails (comm/ring.cpp) ───────┴──── 1/4 each)

 every rank: GPU weights (~72 GiB) · Engram rows on NVMe (~47 GiB) · session store (≤12 GiB) + disk spill
```

`engine/server/service.sh` supervises all of it from rank 0: it takes the ring lock, drops page cache,
copies binaries to ranks 1-3, starts the four ranks and dsfront, restarts with backoff and rotates logs.

## One request, end to end

1. **dsfront** (`frontend/src/server.rs`) takes the OpenAI request, renders it with a port of
   DeepSeek's chat encoding (`encoding.rs`: tools, thinking, reasoning effort) and tokenises it
   (`tokenizer/`). `gate.rs` holds it (or answers 503) while the ring is lent to a development job.
2. **Session match** (`session.rs`): clients don't name conversations, so the prompt is matched by
   text against known sessions; the shared prefix is sent as that session's own token ids, so the
   engine can continue from state it already holds.
3. **Rank 0 schedules** (`engine/server/serve.cpp`): reader and writer threads on the socket, slots
   for concurrent sessions, batching sessions into one step, pausing a run when a new request can
   take a slot, and keeping, evicting or spilling session state (`engine/model/state.cu`, `spill.cpp`).
   Every model call is mirrored on ranks 1-3 by a command (`cmd.cpp`).
4. **Prefill** (`engine/model/prefill.cu`, `engine/kernels/prefill*.cu`) uses CED: the 20 encoder
   layers run over every new prompt token in chunks of up to `--prefill-rows` rows (16384 as served)
   on the tensor cores (MXFP8 / MXFP4 block-scaled MMA), and the decoder runs once over the last 128
   tokens. Engram rows are read from NVMe ahead of need (`engine/engram/store.cpp`, io_uring with a
   hot-row cache).
5. **Decode** (`engine/model/spec.cu`): each step is one CUDA graph. The DSpark draft module
   (`engine/dspark/`) proposes tokens, a confidence gate (opt-in, `GATE=1`: `DSGB10_CF_MLP`,
   `data/cfmlp_cml.bin`) decides how many to verify, and the TP=4 forward (`engine/model/model.cu`)
   checks them: routed experts in `engine/kernels/moe.cu`, sparse attention and the indexer in
   `engine/attn/`.
6. **Sampling** (`engine/model/sample.cu`): each rank reduces its slice of the vocabulary to a few
   candidates, then every rank picks from all four in rank order, so all ranks choose the same token
   without another round trip. Temperature > 0 uses Gumbel-max noise; the pico#8 fix lives here.
7. **Collectives** (`engine/comm/ring.cpp`): GB10 has no GPUDirect RDMA, but host memory is GPU
   memory, so buffers are registered host memory that kernels poll and write directly; one CPU proxy
   thread per rank posts RDMA writes when a GPU flag flips. Partial sums are added in fp32 in the same
   rank order everywhere, so every rank holds bit-identical activations.
8. Tokens stream back through the writer thread to dsfront, which applies stop strings, splits
   reasoning from content, parses tool calls and streams SSE to the client.

## How the model is split (TP=4)

| Part | Split |
|---|---|
| Attention | 16 heads per rank; `wq_b` column-split, `wo_a` 2 groups per rank, `wo_b` row-split |
| Routed experts (MXFP4) | tensor-split: 576 of 2304 intermediate columns per rank, so every rank reads a quarter of every chosen expert (balanced, no all-to-all) |
| Small projections (`wq_a`, `wkv`, router, mHC) | split by output, then all-gathered |
| Indexer | replicated; decode splits compressed positions across ranks and merges 4 × top-512 |
| Head | vocab-split, distributed sampling |
| Embedding | replicated (one 10 KiB row per token) |
| Engram | each rank serves its own rows from NVMe, all-gathered at layers 1 and 14 |

## Where the time goes

- **Decode is memory-bandwidth bound.** A token reads about 13 GB of weights across the model, about
  3.3 GB per rank, so at roughly 235 GB/s per box the floor is about 14 ms per token (about 72 tok/s)
  before speculation. Speculation raises tokens per step, but every verified row brings more experts
  to read, which is why the gate picks the verify length step by step.
- **Prefill is compute bound**, plus Engram reads from NVMe; chunks of 4096+ rows keep the tensor cores
  busy, and CED halves the decoder's share.
- **Prefix reuse is exact.** A follow-up turn continues from the session's live state, a window
  snapshot, or the disk spill; only a cold session is prefilled from scratch.

## The code, by part

Non-blank lines of source, tests excluded.

| Path | Lines | Role | Start with |
|---|---:|---|---|
| `engine/kernels` | 8,800 | decode GEMVs, MoE, prefill GEMMs | `moe.cu`, `prefill.cu` |
| `engine/server` | 8,100 | rank process, scheduler, service scripts | `main.cpp`, `serve.cpp`, `service.sh` |
| `engine/model` | 7,800 | forward pass, spec step, sampling, session state | `model.cu`, `spec.cu`, `sample.cu` |
| `frontend/src` | 8,800 | OpenAI API, chat encoding, tokenizer, sessions | `server.rs`, `session.rs`, `encoding.rs` |
| `engine/weights` | 3,500 | checkpoint converter, verifier, loader | `convert.cpp`, `loader.cpp` |
| `engine/attn` | 3,400 | sparse attention, indexer, compressor | `attn.h` |
| `engine/engram` | 2,500 | NVMe row store | `store.cpp` |
| `engine/comm` | 2,200 | RDMA ring and collectives | `ring.cpp`, `collectives.cu` |
| `engine/dspark` | 1,800 | draft module | `dspark.cu` |

A reasonable reading order: `server.rs` → `serve.cpp` → `model.cu` → `spec.cu` → `dspark.cu` →
`moe.cu` → `ring.cpp`.

## Where this tree differs from upstream

See [PATCHES.md](../PATCHES.md). In the map above: sampling (`sample.cu`, `dspark.cu`), the scheduler
(`serve.cpp`, END_EARLY), the rank process's CPU pinning (`main.cpp`), the ring's RoCE address lookup
(`ring.cpp`), and the front end's session limits and `/metrics` (`main.rs`, `server.rs`, `gate.rs`). In pico
20261214 also: the batch graph's RMSNorm (`model.cu`), the stream parser and the loop guard (`encoding.rs`,
`guard.rs`), 1214's tokenisation by control-token spans (`encoding.rs`, `tokenizer/mod.rs`, `session.rs`), image
prefix reuse (`session.rs`, `serve.cpp`), the service's image encoder (`service.sh`) and the Engram reader's
io-wq affinity (`store.cpp`).
