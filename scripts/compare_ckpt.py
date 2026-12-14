#!/usr/bin/env python3
"""compare_ckpt.py <ckpt_a> <ckpt_b> - compare two safetensors checkpoints.

Headers: every tensor's dtype and shape must match. Bytes: hash the vision tower tensors (vision.*, aligner.*,
image_*) and the image routing biases (*bias_vl) in both, and count how many of all tensors changed (sampled).
"""
import hashlib
import json
import os
import struct
import sys


def headers(ckpt):
    wm = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for shard in sorted(set(wm.values())):
        p = os.path.join(ckpt, shard)
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        for k, v in h.items():
            out[k] = (p, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], tuple(v["shape"]))
    return out


def digest(entry):
    p, off, ln, _, _ = entry
    h = hashlib.sha256()
    with open(p, "rb") as f:
        f.seek(off)
        left = ln
        while left:
            b = f.read(min(left, 64 << 20))
            h.update(b)
            left -= len(b)
    return h.hexdigest()[:16]


a, b = headers(sys.argv[1]), headers(sys.argv[2])
assert set(a) == set(b), f"tensor names differ: {len(set(a) ^ set(b))}"
bad = [k for k in a if a[k][3:] != b[k][3:]]
print(f"{len(a)} tensors; dtype/shape mismatches: {len(bad)}", bad[:5])
vis = sorted(k for k in a if k.startswith(("vision.", "aligner.", "image_")) or k.endswith("bias_vl"))
same_vis = [k for k in vis if digest(a[k]) == digest(b[k])]
print(f"vision tower + bias_vl: {len(vis)} tensors, {len(same_vis)} byte-identical, {len(vis) - len(same_vis)} changed")
tower = [k for k in vis if not k.endswith("bias_vl")]
print(f"  tower only (vision./aligner./image_): {len(tower)} tensors, {sum(1 for k in tower if k in same_vis)} identical")
sample = sorted(a)[:: max(1, len(a) // 400)]
changed = sum(1 for k in sample if digest(a[k]) != digest(b[k]))
print(f"sampled {len(sample)} of all tensors: {changed} changed")
