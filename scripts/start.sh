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
#   SLOTS, BIG_SLOTS  concurrent sessions, of them 1M-context ones  [16, 4]
#   VISION=1     images: service.sh runs the image encoder (tools/vision) in a container on rank 0 beside
#                dsfront, starts it again when it exits and stops it with the service      [0: text only]
#     VISION_IMAGE  a container image with CUDA PyTorch, Pillow and safetensors (aarch64)  [required with VISION=1]
#     VISION_DIR    the vision tower, extracted from CKPT here if it is not yet             [$CKPT-vision]
#     VISION_PORT   the encoder's port on 127.0.0.1                                         [18950]
#   VISION_ADDR  host:port of an image encoder run apart (scripts/vision.sh), instead of VISION=1 [unset]
#   GATE=1       the confidence gate (DSGB10_CF_MLP with data/cfmlp_cml.bin, which provision.sh installs;
#                DSGB10_CF_ALPHA=1.0): fitted on 1017, no gain on 1214 at one stream; outputs the same [0: off]
#   IOWQ_AFF=1   the Engram reader's io-wq workers off the engine's pinned CPUs (DSGB10_IOWQ_AFF=1): for
#                Engram files on ZFS, whose reads never issue inline; no effect on ext4      [0]
#   ENGRAM_PREFAULT=1  the Engram row cache (4 GiB a rank) committed at start (--engram-prefault, upstream
#                PR #55): available memory stays flat while serving instead of falling by up to 4 GiB as
#                the cache fills. On GB10 the committed cache also leaves the device memory the session
#                store is sized from: on a four-Spark fleet the store went from 12.00 to 9.22 GiB a rank  [0]
#   EXTRA_ENGINE_ARGS  more engine flags, e.g. "--setenv DSGB10_FOO=1"
#   EXTRA_FRONT_ARGS   more dsfront flags, e.g. "--stream-tool-args"
#
# The engine settings are upstream's README "run it" block, minus DSGB10_OEA (a lossy expert re-route) and
# the confidence gate (GATE=1 adds it),
# plus END_EARLY (upstream main), this tree's CPU pinning, the faster prefill MoE up kernel (DSGB10_UPV=53),
# 16K-row prefill chunks and the draft settings tuned on a switched fleet, 16 slots, and DSGB10_WIDE_EXACT in
# every wide step (no DSGB10_EXACT_SOLO), so that a request decoded beside others gives the tokens it gives
# alone (PATCHES.md #25). Every one is output-lossless.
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
  unset DSGB10_VISION_CMD
  if [ "${VISION:-0}" = 1 ]; then
    vision_cmd
    front+=" --max-image-rows-in-flight 40000"  # service.sh adds --vision-addr
  elif [ -n "${VISION_ADDR:-}" ]; then
    front+=" --vision-addr $VISION_ADDR --max-image-rows-in-flight 40000"
  fi
  export DSGB10_FRONT_ARGS="$front ${EXTRA_FRONT_ARGS:-}"

  local fabric=""
  case ${FABRIC:-ring} in
    switch) fabric="--setenv DSGB10_RING_DIRECT=2 --setenv DSGB10_RING_RSBAL=1" ;;  # one hop to every rank
    ring)   fabric="" ;;
    *) echo "FABRIC must be ring or switch"; exit 2 ;;
  esac
  export DSGB10_ENGINE_ARGS="--max-ctx 1048576 --slots ${SLOTS:-16} --big-slots ${BIG_SLOTS:-4} \
  --setenv DSGB10_BUDGET=1 \
  --setenv DSGB10_DRAFT1=4 --setenv DSGB10_WIDE=64 \
  --setenv DSGB10_WIDE_COST=24,2.2,57,1.1 \
  --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 \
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
  --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1 \
  --setenv DSGB10_PROXY_CPU=2 --setenv DSGB10_ENGRAM_CPU=3 --setenv DSGB10_END_EARLY=1 \
  --setenv DSGB10_UPV=53 \
  --interleave-pct 0 --prefill-rows 16384 --snap-every 2048"
  # GATE=1: DSGB10_CF_MLP is an absolute path that must be the same on every box (scripts/provision.sh puts it there)
  [ "${GATE:-0}" = 1 ] && DSGB10_ENGINE_ARGS+=" --setenv DSGB10_CF_MLP=$HOME/dsgb10/cfmlp_cml.bin --setenv DSGB10_CF_ALPHA=1.0"
  [ "${IOWQ_AFF:-0}" = 1 ] && DSGB10_ENGINE_ARGS+=" --setenv DSGB10_IOWQ_AFF=1"
  [ "${ENGRAM_PREFAULT:-0}" = 1 ] && DSGB10_ENGINE_ARGS+=" --engram-prefault"
  DSGB10_ENGINE_ARGS+=" ${EXTRA_ENGINE_ARGS:-}"
}

# VISION=1: the image encoder's command for service.sh (DSGB10_VISION_CMD), a container in the
# foreground; service.sh adds --host 127.0.0.1 --port DSGB10_VISION_PORT and passes VISION_PRELOAD=1.
# --init: the encoder is not the container's process 1, so the service's SIGTERM stops it. The name
# keeps it to one: a container of that name already there (scripts/vision.sh's) makes each start fail
# (logs/vision.log) until it is removed, and service.sh start refuses a port something listens on.
vision_cmd() {
  [ -z "${VISION_ADDR:-}" ] || { echo "VISION=1 runs the encoder here; VISION_ADDR names one run elsewhere: set one of them"; exit 2; }
  local image=${VISION_IMAGE:?VISION=1: set VISION_IMAGE to a container image with CUDA PyTorch, Pillow and safetensors}
  local dir=${VISION_DIR:-${CKPT%/}-vision} name=pico-vision
  command -v docker > /dev/null || { echo "VISION=1 needs docker (with the NVIDIA runtime)"; exit 1; }
  if [ ! -f "$dir/vision.safetensors" ]; then
    echo "extracting the vision tower of $CKPT to $dir"
    python3 "$ROOT/scripts/extract_vision.py" "$CKPT" "$dir"
  fi
  local cmd
  printf -v cmd '%q ' docker run --rm --init --name "$name" --no-healthcheck --gpus all --net=host --memory=6g \
    -e VISION_PRELOAD -v "$dir":/model:ro -v "$ROOT/tools/vision":/app:ro --entrypoint python3 "$image" \
    /app/vision_encoder.py --max-images 100 --max-rows 40000
  export DSGB10_VISION_CMD="${cmd% }" DSGB10_VISION_PORT=${VISION_PORT:-18950}
}

case ${1:-} in
serve)       serve_env; exec bash "$SVC" start ;;
restart)     serve_env; exec bash "$SVC" restart ;;
stop)        exec bash "$SVC" stop ;;
stop-forget) exec bash "$SVC" stop --forget ;;
status)      exec bash "$SVC" status ;;
logs)        . "$ROOT/engine/server/fleet.sh" && fleet_load "$FLEET" || exit 2
             tail -n "${2:-50}" -f "$(fleet_local "$FLEET_SERVICE_DIR")/logs/front.log" ;;
*) echo "usage: $0 serve|stop|stop-forget|status|restart|logs [n]" >&2; exit 2 ;;
esac
