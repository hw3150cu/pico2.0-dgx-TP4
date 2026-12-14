#!/usr/bin/env bash
# One-time provisioning of the model files, run on rank 0 after scripts/build.sh.
#
# Cuts the four per-rank weight files (~72 GiB each) and the Engram shards (~47 GiB per rank) from the
# official checkpoint with the engine's own tools, verifies every byte, and installs them, the Engram
# hash map and the confidence-gate weights (data/cfmlp_cml.bin) under ~/dsgb10 on every box. Each rank's
# temporary files are deleted once installed, so rank 0's peak extra disk use is ~150 GB.
#
#   CKPT=/path/to/DeepSeek-V4.1-Flash-1214 FLEET=fleet/my.conf scripts/provision.sh
#
# CKPT: a full local copy of deepseek-ai/DeepSeek-V4.1-Flash-1214 (48 safetensors shards) on rank 0.
# FLEET: the fleet file; ranks 1-3 are reached over SSH at RANK<r>_SSH (passwordless, BatchMode).
# The paths below match fleet/switch.example.conf (~/dsgb10/...); keep them in step with your fleet file.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$ROOT"

CKPT=${CKPT:?set CKPT to the DeepSeek-V4.1-Flash-1214 checkpoint directory}
FLEET=${FLEET:-$ROOT/fleet/my.conf}
OUT=${OUT:-$HOME/dsgb10-provision}
DATA='~/dsgb10'   # on each box, relative to that box's home
B=engine/build/weights
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)

[ -f "$FLEET" ] || { echo "no fleet file $FLEET"; exit 1; }
fleet_get() { sed -n "s/^$1=//p" "$FLEET" | tail -1; }
RANK_SSH=(local "$(fleet_get RANK1_SSH)" "$(fleet_get RANK2_SSH)" "$(fleet_get RANK3_SSH)")
for r in 1 2 3; do [ -n "${RANK_SSH[$r]}" ] || { echo "$FLEET has no RANK${r}_SSH"; exit 1; }; done

[ -x "$B/dsw_convert" ] && [ -x "$B/dsw_verify" ] && [ -x "$B/dsw_load" ] && [ -x engine/build/engram/engram_pack ] \
  || { echo "build tools missing: run scripts/build.sh first"; exit 1; }
n=$(find "$CKPT" -maxdepth 1 -name 'model-*-of-*.safetensors' | wc -l)
[ "$n" = 48 ] || { echo "checkpoint incomplete: $n/48 shards in $CKPT"; exit 1; }

on() {  # on RANK CMD: run a shell command on that rank's box
  if [ "$1" = 0 ]; then bash -c "$2"; else ssh "${SSH_OPTS[@]}" "${RANK_SSH[$1]}" "$2"; fi
}
put() {  # put RANK SRC DEST: copy a file from here to that rank's box
  if [ "$1" = 0 ]; then cp "$2" "${3/#\~/$HOME}"; else scp -q "${SSH_OPTS[@]}" "$2" "${RANK_SSH[$1]}:$3"; fi
}

mkdir -p "$OUT"
echo "== directories and the confidence-gate weights on every box"
for r in 0 1 2 3; do
  on $r "mkdir -p $DATA/weights $DATA/engram $DATA/spill $DATA/bin $DATA/logs $DATA/service"
  put $r data/cfmlp_cml.bin "$DATA/cfmlp_cml.bin"
done

echo "== weight files: partition plan"
"$B/dsw_convert" --ckpt "$CKPT" --rank 0 --plan

for r in 1 2 3 0; do
  echo "== rank $r: convert + verify"
  "$B/dsw_convert" --ckpt "$CKPT" --rank "$r" --out "$OUT/rank$r.dsw"
  "$B/dsw_verify" --ckpt "$CKPT" --file "$OUT/rank$r.dsw" --threads 4
  echo "== rank $r: install + GPU load with CRC check"
  put $r "$OUT/rank$r.dsw" "$DATA/weights/rank$r.dsw"
  put $r "$B/dsw_load" "$DATA/bin/dsw_load"
  on $r "$DATA/bin/dsw_load $DATA/weights/rank$r.dsw --verify-crc --rank $r"
  echo "== rank $r: Engram shards"
  engine/build/engram/engram_pack "$CKPT" "$OUT" "$r"
  put $r "$OUT/engram-l1-r${r}of4.bin" "$DATA/engram/engram-l1-r${r}of4.bin"
  put $r "$OUT/engram-l14-r${r}of4.bin" "$DATA/engram/engram-l14-r${r}of4.bin"
  rm -f "$OUT/rank$r.dsw" "$OUT"/engram-l1-r${r}of4.bin "$OUT"/engram-l14-r${r}of4.bin
done

echo "== Engram hash map"
python3 engine/engram/py/make_hashmap_stdlib.py "$CKPT" "$OUT/engram_hashmap.bin"
for r in 0 1 2 3; do put $r "$OUT/engram_hashmap.bin" "$DATA/engram/engram_hashmap.bin"; done
rm -f "$OUT/engram_hashmap.bin"

echo "== provision OK: $DATA/weights/rank<r>.dsw (CRC-verified), $DATA/engram/, $DATA/cfmlp_cml.bin on every box"
echo "   next: FLEET=$FLEET scripts/build.sh check, then scripts/start.sh serve"
