#!/bin/bash
# Link ComfyUI's models folder to the network volume, start ComfyUI on localhost, then serve the API on $PORT.
# The pod sees the volume at /workspace, serverless at /runpod-volume.
for d in "$MODELS_DIR" /runpod-volume/runpod-slim/ComfyUI/models /runpod-volume/ComfyUI/models /runpod-volume/models; do
  if [ -n "$d" ] && [ -d "$d" ]; then
    echo "[entrypoint] models: $d"
    rm -rf /comfyui/models && ln -s "$d" /comfyui/models
    break
  fi
done
[ -L /comfyui/models ] || echo "[entrypoint] WARNING: no models folder found on /runpod-volume (set MODELS_DIR). /runpod-volume has: $(ls /runpod-volume 2>&1 | head -20 | tr '\n' ' ')"
for f in diffusion_models/${KLEIN_UNET:-flux-2-klein-4b.safetensors} text_encoders/${KLEIN_CLIP:-qwen_3_4b.safetensors} vae/${KLEIN_VAE:-flux2-vae.safetensors}; do
  [ -e "/comfyui/models/$f" ] && echo "[entrypoint] found $f" || echo "[entrypoint] WARNING: missing models/$f"
done

: > /tmp/comfyui.log
( python -u /comfyui/main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --disable-metadata --log-stdout 2>&1 | tee -a /tmp/comfyui.log ) &
cd /app && exec python -m uvicorn server:app --host 0.0.0.0 --port "${PORT:-80}" --log-level info
