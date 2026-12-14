#!/usr/bin/env python3
"""prefill_layers.py nsys.sqlite: per encoder layer of the full 16K-row chunks, where rank 0's GPU time goes.
Kernels are attributed to the NVTX range (chunk / enc / attn / ffn) open on the launching thread when the launch was
made (CUPTI runtime correlation). Main stream = the stream with the most kernel time; comm = the other.
The capture: an NVTX build (-DDSGB10_NVTX=ON) under run4.sh --mode serve ... --profile-from-req N with
WRAP="nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -s none -o OUT", one cold
long prompt as request N, then nsys export -t sqlite."""
import bisect
import collections
import re
import sqlite3
import statistics
import sys

db = sqlite3.connect(sys.argv[1])
S = dict(db.execute("select id, value from StringIds"))
nv = [(s, e, t or S.get(ti, "?"), g) for s, e, t, ti, g in
      db.execute("select start, end, text, textId, globalTid from NVTX_EVENTS where end is not null order by start")]
rt = {c: (s, g) for c, s, g in db.execute("select correlationId, start, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME")}
ks = db.execute("select start, end, streamId, shortName, correlationId, gridX, gridY from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
by_stream = collections.Counter()
for s, e, st, n, c, gx, gy in ks:
    by_stream[st] += e - s
main = by_stream.most_common(1)[0][0]

def ranges_at(t, g):
    out = []
    for s, e, name, gg in nv:
        if s > t:
            break
        if gg == g and s <= t <= e:
            out.append(name)
    return out

layers = collections.defaultdict(lambda: collections.defaultdict(list))  # (chunk, L) -> part -> kernels
chunk_of = {}
for s, e, st, n, c, gx, gy in ks:
    if c not in rt:
        continue
    t, g = rt[c]
    rs = ranges_at(t, g)
    ch = next((r for r in rs if r.startswith("chunk")), None)
    enc = next((r for r in rs if r.startswith("enc L")), None)
    part = next((r.split()[0] for r in rs if r.startswith(("attn L", "ffn L"))), "other")
    if not ch or not enc or "M=16384" not in ch:
        continue
    key = (ch, int(enc[5:]))
    layers[key][part].append((s, e, st, S.get(n, str(n))))

walls, parts = [], collections.defaultdict(list)
names = collections.defaultdict(list)
ffn_detail = collections.defaultdict(list)
keys = sorted(layers, key=lambda k: min(x[0] for p in layers[k].values() for x in p))
for k in keys:
    allk = [x for p in layers[k].values() for x in p]
    m = [x for x in allk if x[2] == main]
    walls.append((max(x[1] for x in allk) - min(x[0] for x in allk)) / 1e6)
    for p, lst in layers[k].items():
        mm = [x for x in lst if x[2] == main]
        if mm:
            parts[p].append((max(x[1] for x in lst) - min(x[0] for x in mm)) / 1e6)
    per = collections.Counter()
    for s, e, st, n in allk:
        per[(n, "main" if st == main else "comm")] += (e - s) / 1e6
    for kk, v in per.items():
        names[kk].append(v)
    f = layers[k].get("ffn", [])
    if f:
        fm = sorted([x for x in f if x[2] == main])
        fc = sorted([x for x in f if x[2] != main])
        downs = [x for x in fm if x[3].startswith("k_moe_down")]
        crs = [x for x in fc if x[3] == "k_moe_combine_rs"]
        up = [x for x in fm if x[3].startswith("k_moe_up")]
        if downs and crs and up:
            ffn_detail["ffn start -> up end"].append((up[-1][1] - fm[0][0]) / 1e6)
            ffn_detail["down group 0 (before any combine-rs)"].append((downs[0][1] - downs[0][0]) / 1e6)
            ffn_detail["downs 1-3 (beside combine-rs)"].append(sum(x[1] - x[0] for x in downs[1:]) / 1e6)
            ffn_detail["combine-rs chain: first start -> last end"].append((crs[-1][1] - crs[0][0]) / 1e6)
            ffn_detail["combine-rs busy"].append(sum(x[1] - x[0] for x in crs) / 1e6)
            ffn_detail["last down end -> last combine-rs end (exposed)"].append((crs[-1][1] - downs[-1][1]) / 1e6)
            ffn_detail["after the chain -> ffn end"].append((fm[-1][1] - crs[-1][1]) / 1e6)
            gaps = [(crs[i + 1][0] - crs[i][1]) / 1e6 for i in range(len(crs) - 1)]
            ffn_detail["gaps between combine-rs kernels (sum)"].append(sum(gaps))
            ffn_detail["combine-rs 0 start - down 0 end"].append((crs[0][0] - downs[0][1]) / 1e6)

med = lambda v: statistics.median(v) if v else 0.0
print(f"full 16K-row chunks: {len(keys)} encoder layers; main stream {main}")
print(f"GPU wall per layer: median {med(walls):.2f} ms (min {min(walls):.2f}, max {max(walls):.2f})")
for p, v in parts.items():
    print(f"  {p}: median {med(v):.2f} ms")
print("FFN detail (median ms per layer):")
for kk, v in ffn_detail.items():
    print(f"  {kk}: {med(v):.2f}")
print("kernels (median ms per layer, by stream):")
for (n, st), v in sorted(names.items(), key=lambda kv: -med(kv[1]))[:28]:
    print(f"  {st:4s} {n[:40]:40s} {med(v):7.2f}  (in {len(v)} layers)")
