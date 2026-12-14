#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 (or 1017, with ENCODING=1017) on four DGX Spark with engine/server/service.sh (run on rank 0).
#
#   scripts/start.sh serve | stop | stop-forget | status | restart | logs [N]
#
# Environment (defaults in brackets):
#   FLEET        the fleet file                                     [fleet/my.conf]
#   CKPT         the checkpoint directory on rank 0 (tokenizer.json) [required for serve]
#   FABRIC       ring (upstream's cabled ring) | switch (switched two-rail RoCE) [ring]
#   ADDR, PORT   where dsfront listens; never 0.0.0.0               [127.0.0.1, 8888]
#   API_KEY_FILE bearer key file, mode 600                          [~/dsgb10/api-key]
#   KEYLESS=1    no API key (refused unless ADDR is loopback)       [0]
#   MODEL_NAME   served model id                                    [deepseek-v4.1-flash]
#   ENCODING     dsfront's chat encoding: 1214 (DeepSeek-V4.1-Flash-1214's tokenisation by control-token
#                spans), 1017 (for the 1017 checkpoint) or v4.1  [1214]
#   SLOTS, BIG_SLOTS  concurrent sessions, of them 1M-context ones  [8, 4]
#   VISION_ADDR  host:port of the optional image encoder (tools/vision, scripts/vision.sh) [unset: text only]
#   EXTRA_ENGINE_ARGS  more engine flags, e.g. "--setenv DSGB10_FOO=1"
#
# The engine settings are upstream's README "run it" block, minus DSGB10_OEA (a lossy expert re-route),
# plus END_EARLY (upstream main), this tree's CPU pinning, the faster prefill MoE up kernel (DSGB10_UPV=53),
# 16K-row prefill chunks and the draft settings tuned on a switched fleet (PATCHES.md). Every one is
# output-lossless.
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
SVC="$ROOT/engine/server/service.sh"

export FLEET=${FLEET:-$ROOT/fleet/my.conf}
[ -f "$FLEET" ] || { echo "no fleet file $FLEET (copy fleet/switch.example.conf or fleet/homelab.conf)"; exit 1; }

serve_env() {
  CKPT=${CKPT:?set CKPT to the checkpoint directory on rank 0 (for tokenizer.json)}
  [ -f "$CKPT/tokenizer.json" ] || { echo "no $CKPT/tokenizer.json"; exit 1; }
  export DSGB10_ADDR=${ADDR:-127.0.0.1} DSGB10_PORT=${PORT:-8888}
  [ "$DSGB10_PORT" = 8888 ] && export DSGB10_PROD=1
  if [ "${KEYLESS:-0}" = 1 ]; then export DSGB10_KEYLESS=1
  else export DSGB10_KEY_FILE=${API_KEY_FILE:-$HOME/dsgb10/api-key}; fi

  local front="--tokenizer $CKPT/tokenizer.json --model-name ${MODEL_NAME:-deepseek-v4.1-flash} --encoding ${ENCODING:-1214}"
  front+=" --table-sessions 1024 --table-tokens 33554432"
  [ -n "${VISION_ADDR:-}" ] && front+=" --vision-addr $VISION_ADDR --max-image-rows-in-flight 40000"
  export DSGB10_FRONT_ARGS="$front"

  local fabric=""
  case ${FABRIC:-ring} in
    switch) fabric="--setenv DSGB10_RING_DIRECT=2 --setenv DSGB10_RING_RSBAL=1" ;;  # one hop to every rank
    ring)   fabric="" ;;
    *) echo "FABRIC must be ring or switch"; exit 2 ;;
  esac
  # DSGB10_CF_MLP: an absolute path that must be the same on every box (scripts/provision.sh puts it there)
  export DSGB10_ENGINE_ARGS="--max-ctx 1048576 --slots ${SLOTS:-8} --big-slots ${BIG_SLOTS:-4} \
  --setenv DSGB10_BUDGET=1 \
  --setenv DSGB10_DRAFT1=4 --setenv DSGB10_WIDE=64 \
  --setenv DSGB10_WIDE_COST=24,2.2,57,1.1 \
  --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 \
  --setenv DSGB10_CF_MLP=$HOME/dsgb10/cfmlp_cml.bin --setenv DSGB10_CF_ALPHA=1.0 \
  --setenv DSGB10_CERT=1 $fabric \
  --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 \
  --setenv DSGB10_L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60 \
  --setenv DSGB10_PF_TUNE=hc,small,down \
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=5 \
  --setenv DSGB10_REUSE_EXACT=1 --setenv DSGB10_HEADG=2 \
  --setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.55 \
  --setenv DSGB10_GATE_SEP=1 \
  --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_LOG=1 --setenv DSGB10_COPY_ENTER=32 \
  --setenv DSGB10_COPY_SHARED=0 --setenv DSGB10_COPY_ROWS=64 \
  --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 \
  --setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1 \
  --setenv DSGB10_PROXY_CPU=2 --setenv DSGB10_ENGRAM_CPU=3 --setenv DSGB10_END_EARLY=1 \
  --setenv DSGB10_UPV=53 \
  --interleave-pct 0 --prefill-rows 16384 --snap-every 2048 ${EXTRA_ENGINE_ARGS:-}"
}

case ${1:-} in
serve)       serve_env; exec bash "$SVC" start ;;
restart)     serve_env; exec bash "$SVC" restart ;;
stop)        exec bash "$SVC" stop ;;
stop-forget) exec bash "$SVC" stop --forget ;;
status)      exec bash "$SVC" status ;;
logs)        tail -n "${2:-50}" -f ~/dsgb10/service/logs/front.log ;;
*) echo "usage: $0 serve|stop|stop-forget|status|restart|logs [n]" >&2; exit 2 ;;
esac
