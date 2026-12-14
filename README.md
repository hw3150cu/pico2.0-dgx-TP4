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

# 6. Optional: the image encoder
CKPT=/path/to/DeepSeek-V4.1-Flash-1214 IMAGE=<torch image> scripts/vision.sh

# 7. Serve (add VISION_ADDR=127.0.0.1:18950 for images)
CKPT=/path/to/DeepSeek-V4.1-Flash-1214 FABRIC=switch scripts/start.sh serve
scripts/start.sh status

# 8. Try it
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H "Authorization: Bearer $(cat ~/dsgb10/api-key)" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Say hi."}]}'
```

`scripts/start.sh` lists every setting (address, port, key, slots, image encoder, extra engine flags) in its
header. `scripts/start.sh logs` follows the front end's log; `stop`, `stop-forget` (also drops kept sessions) and
`restart` do what they say. To serve 1017 instead, provision and serve with its checkpoint directory; a vision
encoder must be extracted from the same checkpoint the engine serves.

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
