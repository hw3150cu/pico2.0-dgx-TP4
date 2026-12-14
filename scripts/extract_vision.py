#!/usr/bin/env python3
"""extract_vision.py <ckpt> <out_dir> - a vision-only checkpoint for pico's vision encoder (tools/vision).

Copies the vision tower tensors (vision.*, aligner.*, image_*) byte for byte into one safetensors file, writes a
model.safetensors.index.json that maps them to it, and copies config.json, inference/ and encoding/ (the encoder
imports the checkpoint's own inference/vision.py and image_processor.py). Then re-reads every tensor and checks its
bytes against the source. Standard library only.
"""
import hashlib
import json
import os
import shutil
import struct
import sys

ck, out = sys.argv[1], sys.argv[2]
wm = json.load(open(os.path.join(ck, "model.safetensors.index.json")))["weight_map"]
want = sorted(k for k in wm if k.startswith(("vision.", "aligner.", "image_")))


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


meta, chunks, off = {}, [], 0
for shard in sorted({wm[k] for k in want}):
    base, h = header(os.path.join(ck, shard))
    for k in want:
        if wm[k] != shard:
            continue
        a, b = h[k]["data_offsets"]
        meta[k] = {"dtype": h[k]["dtype"], "shape": h[k]["shape"], "data_offsets": [off, off + (b - a)]}
        chunks.append((os.path.join(ck, shard), base + a, b - a, k))
        off += b - a

os.makedirs(out, exist_ok=True)
hdr = json.dumps(meta, separators=(",", ":")).encode()
hdr += b" " * (-len(hdr) % 8)
dst = os.path.join(out, "vision.safetensors")
src_hash = {}
with open(dst, "wb") as w:
    w.write(struct.pack("<Q", len(hdr)) + hdr)
    for p, at, ln, k in chunks:
        with open(p, "rb") as r:
            r.seek(at)
            data = r.read(ln)
        assert len(data) == ln
        src_hash[k] = hashlib.sha256(data).hexdigest()
        w.write(data)
json.dump({"metadata": {"source": os.path.basename(ck.rstrip("/")), "note": "vision tower only, for tools/vision"},
           "weight_map": {k: "vision.safetensors" for k in want}}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
shutil.copy2(os.path.join(ck, "config.json"), out)
for d in ("inference", "encoding"):
    if os.path.isdir(os.path.join(ck, d)):
        shutil.copytree(os.path.join(ck, d), os.path.join(out, d), dirs_exist_ok=True)

base, h = header(dst)
with open(dst, "rb") as r:
    for k in want:
        a, b = h[k]["data_offsets"]
        r.seek(base + a)
        assert hashlib.sha256(r.read(b - a)).hexdigest() == src_hash[k], k
print(f"{len(want)} tensors, {off / 2**30:.2f} GiB -> {dst}; re-read check OK")
