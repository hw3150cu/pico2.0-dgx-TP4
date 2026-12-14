#!/usr/bin/env bash
# Optional image input: extract the checkpoint's vision tower and serve it with tools/vision (run on the box that
# hosts the encoder; rank 0 or any box on the fabric). Then serve with VISION_ADDR=<host>:<port> scripts/start.sh serve.
# (VISION=1 scripts/start.sh serve runs the encoder as a part of the service instead; README "Images".)
#
#   CKPT=/path/to/DeepSeek-V4.1-Flash-1214 IMAGE=<image with torch, PIL, safetensors> scripts/vision.sh
#
# Environment (defaults in brackets):
#   CKPT         the full checkpoint (only its vision tensors and inference/ code are read)        [required]
#   VISION_DIR   where the vision-only copy goes (~0.9 GiB)                    [$CKPT-vision]
#   IMAGE        a container image with CUDA PyTorch, Pillow and safetensors (aarch64)               [required]
#   VISION_HOST  listen address: loopback, or a private fabric address; the port has no auth  [127.0.0.1]
#   VISION_PORT  [18950]        NAME  container name [pico-vision]
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
CKPT=${CKPT:?set CKPT to the checkpoint directory}
IMAGE=${IMAGE:?set IMAGE to a container image with torch, PIL and safetensors}
VISION_DIR=${VISION_DIR:-${CKPT%/}-vision}
VISION_HOST=${VISION_HOST:-127.0.0.1} VISION_PORT=${VISION_PORT:-18950} NAME=${NAME:-pico-vision}

# The vision tower (vision.*, aligner.*, image_*: 266 tensors) copied byte for byte and re-read against the source.
[ -f "$VISION_DIR/vision.safetensors" ] || python3 "$ROOT/scripts/extract_vision.py" "$CKPT" "$VISION_DIR"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --restart unless-stopped --no-healthcheck --gpus all --net=host --memory=6g \
  -e VISION_PRELOAD=1 -v "$VISION_DIR":/model:ro -v "$ROOT/tools/vision":/app:ro \
  --entrypoint python3 "$IMAGE" /app/vision_encoder.py --host "$VISION_HOST" --port "$VISION_PORT" \
  --max-images 100 --max-rows 40000
sleep 30
docker logs --tail 3 "$NAME"
echo "serve with: VISION_ADDR=$VISION_HOST:$VISION_PORT scripts/start.sh serve"
