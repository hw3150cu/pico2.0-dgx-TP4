# pico 20261214

A standalone C++20/CUDA and Rust inference server for **DeepSeek-V4.1-Flash-1214 on four NVIDIA DGX Spark**
(GB10), tensor-parallel 4, with no Python, PyTorch or NCCL in the serving path. Every setting is
output-lossless: the tokens are the model's own greedy or sampled choices.

The name follows DeepSeek's checkpoint naming: pico 20261214 serves DeepSeek-V4.1-Flash-1214. It also serves
DeepSeek-V4.1-Flash-1017 unchanged, because the two checkpoints share the architecture, the 96,085 tensor names,
dtypes and shapes, and the prompt format.

Lineage: [blaesus/dsgx10](https://github.com/blaesus/dsgx10) (Andy Shu) -> [Picom-code/pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4)
v2.0 -> pico-core (a trimmed fork) -> this tree. [PATCHES.md](PATCHES.md) lists every change against pico v2.0.

> **Draft.** Measurements are being collected; see [Measured](#measured).

## What is new in 20261214

- **DeepSeek-V4.1-Flash-1214** provisioning and serving, with its own vision tower (all 266 vision tensors changed
  from 1017).
- **A faster prefill MoE kernel** (`DSGB10_UPV=53`, PATCHES.md #12): prefill +1.8 % to +3.1 %, bitwise-identical
  outputs.
- **16K-row prefill chunks** and draft settings tuned on a switched fleet (PATCHES.md #13).

## What's here

| Path | What |
|---|---|
| `engine/` | the per-box engine `dsgb10_rank` (kernels, model, scheduler, RDMA ring, Engram store, weight converter) and its tests |
| `frontend/` | `dsfront`, the OpenAI-compatible HTTP server on rank 0 |
| `scripts/` | `build.sh`, `provision.sh`, `start.sh`, `vision.sh`; `extract_vision.py`, `compare_ckpt.py` |
| `tools/vision/` | the image encoder (optional; PyTorch, in a container) |
| `fleet/` | `switch.example.conf` (switched fabric) and upstream's `homelab.conf` (cabled ring, with every key explained) |
| `checksums/` | SHA-256 of the checkpoint files and the Hugging Face revision this release was checked against |
| `data/cfmlp_cml.bin` | the confidence gate's weights (5.5 KB) |

## Requirements

- 4 × DGX Spark (GB10, 128 GB), CUDA 13.0, Ubuntu / DGX OS.
- The ConnectX-7 ports either cabled in a ring (`fleet/homelab.conf`) or on a switch with one port per PCI
  domain on every box (`fleet/switch.example.conf`).
- On rank 0: cmake ≥ 3.28, Rust (cargo), `libibverbs-dev`, Python 3, passwordless SSH to ranks 1-3, and a full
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
`restart` do what they say. To serve 1017 instead, provision and serve with its checkpoint directory; a vision
encoder must be extracted from the same checkpoint the engine serves.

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

Known difference: DeepSeek's 1214 reference encoder (`encoding/encoding.py`) now tokenizes control-token strings
that appear inside message text as plain text. `frontend/src/encoding.rs` follows the 1017 encoder; the rendered
prompt text is the same, and this tokenizer change is not ported yet.

## Measured

To be added: sparkDash decode (1-8 concurrent streams), cold prefill (8K-256K) and the sparkDash quality suite,
on a four-Spark switched fleet, 1214 against 1017 on the same build.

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
  100menotu001 (#12), vesatikkanen (#20), cawilliamson (#36, #38).

## Licence

MIT (upstream's LICENSE, unchanged). Lineage and third-party material: [NOTICE](NOTICE).
