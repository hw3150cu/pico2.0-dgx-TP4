# pico 20261214

A standalone C++20/CUDA and Rust inference server for **DeepSeek-V4.1-Flash-1214 on four NVIDIA DGX Spark**
(GB10), tensor-parallel 4, with no Python, PyTorch or NCCL in the serving path. Every setting is
output-lossless: the tokens are the model's own greedy or sampled choices.

The name follows DeepSeek's checkpoint naming: pico 20261214 serves DeepSeek-V4.1-Flash-1214. It also serves
DeepSeek-V4.1-Flash-1017 unchanged, because the two checkpoints share the architecture, the 96,085 tensor names,
dtypes and shapes, and the prompt format.

Lineage: [blaesus/dsgx10](https://github.com/blaesus/dsgx10) (Andy Shu) → [Picom-code/pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4)
v2.0 → this tree (a trimmed fork). [PATCHES.md](PATCHES.md) lists every change against pico v2.0.

## What is new in 20261214

- **DeepSeek-V4.1-Flash-1214** provisioning and serving, with its own vision tower (all 266 vision tensors changed
  from 1017).
- **Faster prefill MoE kernel** (`DSGB10_UPV=53`, [PATCHES.md](PATCHES.md) #12): prefill +1.8% to +3.1%,
  bitwise-identical outputs.
- **16K-row prefill chunks** and draft settings tuned on a switched fleet (#13); the confidence gate is off by default
  (`GATE=1` turns it on): fitted on 1017, it gave no gain on 1214 at one stream.
- **1214 tokenisation** (`--encoding 1214`, default in `scripts/start.sh`; #17): control-token strings inside messages
  are treated as ordinary text, matching DeepSeek's reference encoder.
- **Tool calls:** parsed anywhere in the output, malformed protocol answered as an error instead of content (#15, with
  1214's grounding markers preserved in output, #22); the loop guard ignores tool-call blocks so repetitive arguments
  are not cut (#16); opt-in `--stream-tool-args` (#20).
- **Batched decoding** bit-identical to solo runs: at 9–16 rows (#14) and in the wide steps of 5–8 concurrent streams
  (no `DSGB10_EXACT_SOLO`, #25). **16 slots** (#25): 16 streams decode together (+57% at c16).
- **Optional images:** `VISION=1` runs the encoder as part of the service (#18), and image turns get prefix reuse (#19).
  Opt-in io-wq affinity for Engram files on ZFS (`IOWQ_AFF=1`, #21).
- **Sessions:** a session a request forks from is pinned until that request ends (#23). Opt-in Engram row-cache
  prefaulting (`ENGRAM_PREFAULT=1`, #24).
- [Upstream issues and PRs](#upstream-issues-and-prs) carried in this release, and those not taken.

## What's here

| Path | What |
|---|---|
| `engine/` | the per-box engine `dsgb10_rank` (kernels, model, scheduler, RDMA ring, Engram store, weight converter) and its tests |
| `frontend/` | `dsfront`, the OpenAI-compatible HTTP server on rank 0 |
| `scripts/` | `build.sh`, `provision.sh`, `start.sh`, `vision.sh`; `extract_vision.py`, `compare_ckpt.py` |
| `tools/vision/` | the image encoder (optional; PyTorch, in a container) |
| `fleet/` | `switch.example.conf` (switched fabric) and upstream's `homelab.conf` (cabled ring, with every key explained) |
| `checksums/` | SHA-256 of the checkpoint files and the Hugging Face revision this release was checked against |
| `data/cfmlp_cml.bin` | the confidence gate's weights (5.5 KB; used with `GATE=1`) |

## Requirements

- 4 × DGX Spark (GB10, 128 GB), CUDA 13.0, Ubuntu / DGX OS.
- The ConnectX-7 ports either cabled in a ring (`fleet/homelab.conf`) or on a switch with one port per PCI
  domain on every box (`fleet/switch.example.conf`).
- On rank 0: CMake ≥ 3.28, Rust (cargo), `libibverbs-dev`, Python 3, passwordless SSH to ranks 1–3, and a full
  copy of [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
  (about 476 GB).
- Disk on every box: about 128 GB for its weight file and Engram shards, plus room for the session spill (up to
  about 33 GB). Rank 0 needs about 150 GB more while provisioning.
- For images (optional): Docker with the NVIDIA runtime and an aarch64 image with CUDA PyTorch, Pillow and
  safetensors.

## Quick start (on rank 0)

```bash
# 0. The checkpoint, checked against the published hashes
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision "$(cat checksums/DeepSeek-V4.1-Flash-1214.revision)" \
  --local-dir /path/to/DeepSeek-V4.1-Flash-1214
( cd /path/to/DeepSeek-V4.1-Flash-1214 && sha256sum -c --quiet "$OLDPWD/checksums/DeepSeek-V4.1-Flash-1214.sha256" )

# 1. Describe your four boxes (this file stays out of git)
cp fleet/switch.example.conf fleet/my.conf      # or fleet/homelab.conf for a cabled ring
$EDITOR fleet/my.conf

# 2. Build the engine and the front end
scripts/build.sh

# 3. Cut, verify and install the model files on all four boxes (once; about 30 minutes)
CKPT=/path/to/DeepSeek-V4.1-Flash-1214 scripts/provision.sh

# 4. Check the ring and collectives (~1 minute)
FABRIC=switch scripts/build.sh check            # FABRIC=ring for a cabled ring

# 5. An API key (or KEYLESS=1 when serving on 127.0.0.1 only)
( umask 077; openssl rand -hex 24 > ~/dsgb10/api-key )

# 6. Serve (text only; add VISION=1 VISION_IMAGE=<torch image> for images, below)
CKPT=/path/to/DeepSeek-V4.1-Flash-1214 FABRIC=switch scripts/start.sh serve
scripts/start.sh status

# 7. Try it
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H "Authorization: Bearer $(cat ~/dsgb10/api-key)" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Say hi."}]}'
```

`scripts/start.sh` lists every setting (address, port, key, slots, image encoder, extra engine flags) in its
header. `scripts/start.sh logs` follows the front end's log; `stop`, `stop-forget` (also drops kept sessions) and
`restart` do what they say. To serve 1017 instead, provision and serve with its checkpoint directory and
`ENCODING=1017`; a vision encoder must be extracted from the same checkpoint the engine serves.

### Options of `scripts/start.sh` added in this release

| Variable | Default | What |
|---|---|---|
| `ENCODING` | `1214` | dsfront's `--encoding`: `1214` (DeepSeek-V4.1-Flash-1214's tokenisation by control-token spans), `1017` (for the 1017 checkpoint) or `v4.1` |
| `VISION` | `0` | `1`: the image encoder as a part of the service ([Images](#images-optional)) |
| `VISION_IMAGE` | (required with `VISION=1`) | the encoder's container image (CUDA PyTorch, Pillow, safetensors; aarch64) |
| `VISION_DIR` | `$CKPT-vision` | the extracted vision tower |
| `VISION_PORT` | `18950` | the encoder's port on 127.0.0.1 |
| `GATE` | `0` | `1`: the confidence gate (`DSGB10_CF_MLP=~/dsgb10/cfmlp_cml.bin`, installed by `scripts/provision.sh`, and `DSGB10_CF_ALPHA=1.0`). Off by default: on DeepSeek-V4.1-Flash-1214 the 1017-fitted gate gave no gain at one stream (sdbench c1: gate on 100.2-106.8 tok/s, off 105.6-105.7, the same output hash in all 6 runs). Outputs are the same either way |
| `IOWQ_AFF` | `0` | `1`: `--setenv DSGB10_IOWQ_AFF=1`, for Engram files on ZFS ([below](#engram-reads-on-zfs-optional)) |
| `ENGRAM_PREFAULT` | `0` | `1`: `--engram-prefault` (upstream PR #55): the Engram row cache (4 GiB a rank) is committed at start, so a rank's available memory stays flat instead of falling by up to 4 GiB as the cache fills. On GB10 the committed cache also leaves the device memory the session store is sized from: on the fleet below the store went from 12.00 to 9.22 GiB a rank, with no decode gain ([Measured](#measured)) |
| `EXTRA_FRONT_ARGS` | empty | more dsfront flags, for example `--stream-tool-args` ([below](#streaming-tool-calls-in-pieces-optional)) |

### Front-end flags, protocol handling and loop guard

- **New `dsfront` flags:** `--encoding 1214`, `--stream-tool-args`, `--protocol-error-dir DIR` (also
  `DSFRONT_PROTOCOL_ERROR_DIR`; off by default — writes a failed parse's raw bytes and token ids to a new private
  directory; contains conversation text), and `DSFRONT_DUMP_DIR` for `--dump-dir` (which now also writes each output's
  raw bytes as `N.out.bin`).
- **Tool-call protocol errors:** a malformed or unfinished tool call (unparseable DSML, DSML in a request without
  tools, or a call cut off by `max_tokens` or a stop string) is returned as an error (HTTP 500, or a stream error event:
  `"malformed model output protocol: ..."`), never as assistant content.
- **Reserved tokens & grounding markers:** in reasoning and content, reserved model tokens (`<｜User｜>`,
  `<｜Assistant｜>`, `<think>` or `</think>` in content, stray `</｜DSML｜ ...>` close tags) are dropped, matching
  DeepSeek's reference parser. 1214's eight grounding markers (`<｜ref｜>`, `<｜box｜>`, `<｜point｜>`, `<｜polygon｜>`
  and their closes) are preserved in both text and tool-call arguments, and any `<｜` or `<|` that does not close as a
  reserved token (`name｜>`, no whitespace, ≤ 64 bytes) stays plain text.
- **Repetition guard:** (`--no-loop-guard` disables it) stops a reply that repeats a 32–256-token n-gram 4 times, one
  token 64 times, or 8 identical lines of 16+ characters; it ignores tokens inside tool-call blocks.

### Images (optional)

The default is text only: no PyTorch and no container are needed, and image parts are refused. With `VISION=1`,
`engine/server/service.sh` runs the image encoder (`tools/vision`) on rank 0 as a part of the service
(`DSGB10_VISION_CMD`, upstream PR #15): in a container in the foreground (`docker run --rm --init --name
pico-vision ...`), on `127.0.0.1:$VISION_PORT`; it starts the encoder before the engine (its weights load while text
is already served), starts it again when it exits (after 2, 10, 60, 300 s, then every 15 minutes; these exits never
count as service failures), stops it with the service, gives dsfront `--vision-addr`, and reports it in
`scripts/start.sh status` (its log is `logs/vision.log`). While it is down, image requests answer 503 and text is
unaffected.

```bash
CKPT=/path/to/DeepSeek-V4.1-Flash-1214 FABRIC=switch VISION=1 VISION_IMAGE=<torch image> scripts/start.sh serve
```

| Variable | Default | What |
|---|---|---|
| `VISION` | `0` | `1`: the encoder runs as a part of the service |
| `VISION_IMAGE` | (required with `VISION=1`) | an aarch64 container image with CUDA PyTorch, Pillow and safetensors |
| `VISION_DIR` | `$CKPT-vision` | the vision tower (266 tensors, about 0.9 GiB); extracted from `CKPT` with `scripts/extract_vision.py` at the first `serve` if it is not there |
| `VISION_PORT` | `18950` | the encoder's port on 127.0.0.1 |
| `VISION_ADDR` | unset | instead of `VISION=1`: `host:port` of an encoder run apart, for example by `scripts/vision.sh` (setting both is refused) |

`scripts/vision.sh` still starts the encoder by hand (`docker run -d --restart unless-stopped`, container
`pico-vision`); serve with `VISION_ADDR=127.0.0.1:18950` then. A container named `pico-vision` that is already
there (that one, or one left behind) makes the service's encoder fail to start until `docker rm -f pico-vision`,
and `service.sh start` refuses a port something already listens on. The encoder takes about 1.3 GiB of rank 0's
GPU memory and stays up while the ring is lent.

Image turns get the prefix reuse text turns get (upstream PR #41): a request with images is planned against the
session table and kept (`kFlagKeep`), and a shared prefix is reused only where the session's ids are the prompt's
own and every image inside it has the same position, rows and hash (two images of one size spell the same ids; an
encoder that sends no hash is never reused past its images). The engine sends only the spans past the reused prefix
to the other ranks. The encoder keeps each image's rows by sha256 (`vision_encoder.py --cache-mb N`, default 1024;
0: off), so an image a conversation re-sends every turn is not encoded again. Image sessions now count against the
session table and the engine's session store like text sessions of the same length. The saved session table
(`--table-file`) is now format `DSFT0002` (sessions carry their image spans); a `DSFT0001` table from before is
still read.

### Streaming tool calls in pieces (optional)

By default a stream carries each tool call in one chunk, once the call is complete. With `--stream-tool-args`
(`EXTRA_FRONT_ARGS=--stream-tool-args scripts/start.sh serve`; upstream PR #7) a stream carries the call's id and
name as soon as the name has parsed, then its arguments as they arrive, as OpenAI streams them. The arguments are
the same bytes either way, answers that are not streamed are unchanged, and reasoning and content are the same
chunks. A call that turns out malformed or is cut off (`max_tokens`, a stop string) ends the stream with an error
event, as without the flag, but its client has already seen the call start and part of its arguments, which do not
parse as JSON (they lack at least the closing brace).

### Engram reads on ZFS (optional)

The Engram store's reader thread is pinned to one core (`DSGB10_ENGRAM_CPU`, 3 in `scripts/start.sh`). A read the
kernel cannot issue inline goes to an io_uring io-wq worker, and those inherit the reader's affinity, so on a
filesystem without `IOCB_NOWAIT` (ZFS among them; every read takes that path there) all Engram reads share that
one core. `IOWQ_AFF=1 scripts/start.sh serve` (engine `DSGB10_IOWQ_AFF=1`; upstream PR #37, opt-in here) sets
`IORING_REGISTER_IOWQ_AFF` after the reader's first submit, to the CPUs it may use except its own and those the
engine's other pinned threads hold as configured (`DSGB10_PROXY_CPU`, `DSGB10_MAIN_CPU`, serve's I/O threads on
CPU 12, the probe ring with `--wave-probe`). Rank logs say `engram: rank N: worker on CPU 3, io-wq workers on CPUs
...`. On ext4 reads issue inline and the setting has no effect. The PR measured, on ZFS, 1 KiB O_DIRECT random
reads at depth 128 going from 19.5k/s to 241k/s and cold prefill from about 4.7k to 9.35k tok/s. Workers that the
first submit already started keep the reader's core until they exit when idle.

### Checkpoint comparison

`python3 scripts/compare_ckpt.py <old> <new>` checks that two checkpoints have the same tensor names, dtypes and
shapes, and reports which weights changed.

## Checks for this release

| Check | Result |
|---|---|
| Checkpoint files vs Hugging Face SHA-256 (51 files) | all match |
| Tensor names, dtypes, shapes vs 1017 | identical (96,085 tensors); the weights themselves changed |
| Prompt format vs 1017 (DeepSeek's five encoding tests, chat template) | identical rendered text |
| Converter verify, every rank | 1,609 tensors, 0 bad, every byte compared with the checkpoint |
| Device load CRC, every rank | match |
| Engram hash map | the map the engine was validated with |
| Vision tower extract | 266 tensors, byte-identical to the checkpoint |
| Confidence gate on vs off, same prompt | identical output (the gate only chooses which drafts are verified) |
| Prompt text vs 1214's `encoding.py` (`dsfront enccheck`, upstream's `gen_encoding_cases.py`) | 6,305 encode and 4,009 parse cases, 0 mismatches (v4.1: 6,201 / 4,009; 1017: 6,305 / 4,009) |
| Token ids vs 1214's `tokenize_prompt` (`--encoding 1214`) | 7,328 prompts and 1,513 session cases (7,368 requests), 0 mismatches |
| Front end `cargo test` (with `DSFRONT_TEST_TOKENIZER` set to the checkpoint's `tokenizer.json`) | 88 passed (86 lib + 2 bin) |

How `--encoding 1214` was validated: `frontend/tools/gen_tokenize_cases.py --checkpoint <1214> --out cases.jsonl
--from <upstream gen_encoding_cases.py output>` runs the checkpoint's own `encoding.py` (`encode_messages` and
`tokenize_prompt`, with a `tokenizers.Tokenizer` of the checkpoint's `tokenizer.json`; `transformers` is not
needed) over DeepSeek's five `encoding/tests/test_input_*.json` in both thinking modes, targeted cases with
control-token strings (`<｜User｜>`, `</think>`, `｜DSML｜`, BOS/EOS, grounding markers, a whole prompt quoted)
inside user, system, tool-result, tool-schema, reminder, assistant and argument text, every effort form, tools,
images, tasks, context splits and two 300 KB prompts, 1,500 random conversations, and upstream's 6,305 encode
cases. `dsfront enccheck cases.jsonl --encoding 1214 --tokenizer <1214>/tokenizer.json` renders each case,
tokenises it (on one thread and on eight) and compares the ids; each session case sends its requests (the turns of
a conversation, and conversations that share text where one has a control token and the other the same string as
text) through one session table and compares the planned ids, reused prefix included, with the cold reference ids.
Result: 0 mismatches; 5,643 of the 7,368 requests reused a kept session (1.89 M of 2.39 M ids). As controls, the
same cases under `--encoding 1017` give 4,975 mismatches, and the session table without its control-token check
gives 2. The one rendering difference between 1017's and 1214's `encoding.py` in these cases (1214 refuses
assistant content that is not a string) is followed under `--encoding 1214`.

## Measured

Four DGX Spark (GB10), switched two-rail RoCE fabric, DeepSeek-V4.1-Flash-1214, `scripts/start.sh` defaults
(`FABRIC=switch`), 2026-12-14, using [sparkDash](https://github.com/MiaAI-Lab/sparkDash) benchmarks.

**Decode** — aggregate and slowest-stream tok/s (greedy, thinking off, prose prompts, 2,048 tokens/stream; 16 slots,
exact wide steps #25, one run; prior 8-slot runs were within 1% at c1–c8):

| Concurrent streams | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Aggregate tok/s | 105.4 | 144.7 | 195.0 | 254.8 | 348.9 |
| Slowest stream, tok/s | 105.4 | 72.6 | 48.9 | 32.0 | 21.9 |

**Cold prefill** — nothing reused, tok/s (range across builds of this release):

| Context | 8K | 16K | 32K | 128K | 256K |
|---|---:|---:|---:|---:|---:|
| tok/s | 11,883–12,021 | 11,955–11,994 | 11,864–11,888 | 11,738–11,770 | 11,590–11,616 |

**Quality** (sparkDash quality suite, scoring v5, thinking on): **98.2%** — qa 150/150, reasoning 200/200,
arithmetic 200/200, tracking 199/200, GSM8K 188/188, MMLU-Pro 254/300 (17 of the 300 hit the suite's
6,144-token cap). Measured before PATCHES.md #22–#24, which change neither prompt tokens nor plain-text answers.

**Non-default settings** (same decode benchmark, aggregate tok/s, one run each):

| Setting | c4 | c8 | c16 | Note |
|---|---:|---:|---:|---|
| 8 slots, `DSGB10_EXACT_SOLO=136` (previous defaults) | 194.6 | 252.3 | 221.8 | 8 streams at once differ from each alone |
| `DSGB10_WIDE=0` (no wide steps) | 193.9 | 236.3 | — | 8 streams identical to solo |
| `ENGRAM_PREFAULT=1` (two runs) | 190.7, 181.7 | 245.5, 247.9 | — | session store 12.00 → 9.22 GiB/rank |

## Upstream issues and PRs

Against [Picom-code/pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4), as of this release.

Carried or fixed here (ordered by [PATCHES.md](PATCHES.md)):

| Upstream | What | Here |
|---|---|---|
| issue #8, PRs #3 (ofan), #40 (ajclark) | sampler noise could be +inf at temperature > 0 | #1 (same fix as #3 / #40) |
| PR #36 (cawilliamson) | session table limits | #3 |
| PR #10 (SvangenStudios) | RoCE GID by address | #4 |
| PRs #12 / #20 (100menotu001, vesatikkanen) | `GET /metrics` | #5 |
| PR #38 (cawilliamson) | prefill interleave | #11 |
| issue #18, PR #19 (grisetio) | 9–16-row batch steps not bit-identical with `DSGB10_EXACT_SOLO` | #14 |
| PR #2 (ofan) | tool calls anywhere, malformed protocol as an error | #15 |
| issue #35 (jcrapsey) | loop guard stopped valid tool calls | #16 (this tree's fix) |
| PR #15 (mpfaffenberger) | vision encoder as part of the service | #18 |
| PR #41 (imadcat; rebase of #9 by thkempka) | prefix reuse for image turns | #19 |
| issue #14, PR #7 (mpfaffenberger) | stream tool calls in pieces | #20 (opt-in) |
| PR #37 (cawilliamson) | io-wq workers off the Engram reader's CPU | #21 (opt-in) |
| PR #29 (sayyidfareed) | fork parent evicted by the fork's own plan | #23 (smaller fix) |
| PR #55 (cryptobandit-builds), issue #27 | Engram row cache committed at start | #24 (opt-in, as upstream) |
| issue #27 (letsrock85) | limited reasoning levels; no `/metrics`; memory growth | `reasoning_effort` takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `ultra`, `max` and 1–100; `/metrics` is #5; memory growth is the Engram cache filling (≤ 4 GiB/rank, inside reserved room), flat with `ENGRAM_PREFAULT=1` (#24) |

Not taken in this release: #21, #23, #25, #26, #30 and #33 (text checkpoints and fork selection), #39 and #49 (more
`/metrics` series), #47 (Anthropic Messages API), #51 (`dsfront` default encoding; `scripts/start.sh` passes
`--encoding` itself), #52 (multimodal prefix cache overlapping #41; encoder-side cache is #19 here), and #54
(`--prefill-chunk`; `--interleave-pct`, #11, already lets paused requests decode between a long prefill's chunks).

## Works with sparkDash

The front end is compatible with [sparkDash](https://github.com/MiaAI-Lab/sparkDash) (MiaAI-Lab) as it is: sparkDash
identifies the server from its model card (`owned_by: "dsgb10"`), reads its live counters from `GET /metrics`
(the `tensorfold:` series: requests running and waiting, generated, prompt and cached tokens, time to first token,
prefill time), and runs its decode, prefill and quality benchmarks against the OpenAI endpoint. The `/metrics`
endpoint is the community port of upstream PRs #12 / #20 (PATCHES.md #5). Thanks to MiaAI-Lab for sparkDash and its
pico support.

## Credits

- **[Picom-code/pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4)** (Patrick Moorhead): pico v2.0, the multi-user
  server, 1M context, the wide step, the stack4 drafting levers and the confidence gate, the vision and video
  input; this tree is cut from it.
- **[blaesus/dsgx10](https://github.com/blaesus/dsgx10)** (Andy Shu): the engine, kernels, RDMA ring, DSpark drafter
  support and front end that pico builds on.
- **[DeepSeek](https://huggingface.co/deepseek-ai)**: DeepSeek-V4.1-Flash-1214 and -1017, the DSpark drafter, the
  reference encoding and inference code (MIT).
- **[MiaAI-Lab](https://github.com/MiaAI-Lab)**: sparkDash, and upstream's thinking, 100-image and video input
  (pico-dgx-ds4 PRs #4, #5, #6).
- **Community fixes carried here** (PATCHES.md): calvarado2004 (#8), ajclark (#40), SvangenStudios (#10),
  100menotu001 (#12), vesatikkanen (#20), cawilliamson (#36, #38, #37), grisetio (#19, issue #18), ofan (#2),
  mpfaffenberger (#15, #7, issue #14), imadcat (#41) and thkempka (#9), jcrapsey (issue #35),
  sayyidfareed (#29), cryptobandit-builds (#55).

## License

MIT ([LICENSE](LICENSE)). Lineage and third-party material: [NOTICE](NOTICE).
