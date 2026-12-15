# serverless_klein4b

RunPod serverless worker: **FLUX.2 [klein] 4B** (distilled) behind the same OpenAI-style image API that DeepInfra serves.
It works with storyteller (and any OpenAI image client) unchanged: text-to-image, and edits with **1–4 reference images**.
Inside, it runs ComfyUI with the graph from the official *Flux.2 Klein 4B Distilled* templates: 4 steps, CFG 1, euler,
and each reference chained through `ReferenceLatent`.

## API

| Route | Body | Does |
|---|---|---|
| `POST /v1/images/generations` (also `/v1/openai/images/generations`) | JSON `{prompt, size?, n?, seed?, response_format?, steps?}` | text to image |
| `POST /v1/images/edits` (also `/v1/openai/images/edits`) | multipart: `image` (1–4 files: repeat the field, or use `image[]`), `prompt`, `size?`, `n?`, `seed?` — or JSON with `image` as base64 / data URI / URL, or a list | new image from references |
| `GET /v1/models` | | lists `flux2-klein-4b` |
| `GET /ping` | | 204 while starting, 200 when ready (the load balancer's health check) |

- Response: `{"created": …, "data": [{"b64_json": "<png>"}]}` (`response_format: "url"` gives a data URI in `url`).
- `size`: e.g. `768x1344`, rounded to multiples of 16, 256–2048. The output is always the requested size, even when reference 1 is square.
- References are image 1, image 2, … in the order sent, so prompts can say "the man from image 1 in the setting of image 3".
- `model` is accepted and ignored: this worker serves one model.
- Errors: `{"error": {"message", "type"}}` with 400 (bad input), 500 (generation failed, with the reason), 503 (still starting).

## Setup

1. **Models on the network volume**, where the pod already has them (`/workspace/runpod-slim/ComfyUI/models`):
   `diffusion_models/flux-2-klein-4b.safetensors`, `text_encoders/qwen_3_4b.safetensors`, `vae/flux2-vae.safetensors`.
   Serverless mounts the volume at `/runpod-volume`, and `entrypoint.sh` links ComfyUI's models folder there
   (set `MODELS_DIR` for another location). Other file names: set `KLEIN_UNET` / `KLEIN_CLIP` / `KLEIN_VAE`.
2. **Endpoint:** New endpoint → from this GitHub repo → endpoint type **Load balancer** (not Queue).
   - GPU: 5090 (32 GB; Klein 4B bf16 plus the text encoder fits easily). Attach the network volume, so the endpoint runs in its datacenter.
   - Expose HTTP port **80**; env `PORT=80`, `PORT_HEALTH=80` (both are in the image already). Health check path `/ping`.
   - Active workers 0, a short idle timeout (e.g. 60 s) and FlashBoot on.
3. **Call it** at `https://<ENDPOINT_ID>.api.runpod.ai/v1/images/...` with `Authorization: Bearer <RUNPOD_API_KEY>`.

The first request after idle waits for a cold start: container start, ComfyUI start and the models loading. At start-up the
worker loads the models with one tiny 1-step render (`WARMUP=0` turns that off) and only then answers `/ping` with 200, so
the load balancer never sends a request to a worker that is still loading.

## storyteller

```bash
STORYTELLER_IMAGE_PROVIDER=local
STORYTELLER_IMAGE_URL=https://<ENDPOINT_ID>.api.runpod.ai
STORYTELLER_IMAGE_KEY=<RUNPOD_API_KEY>
```

Text-to-image and the current one-image model sheet work as they are. To send the characters and location as separate references
(1–4 images, which Klein handles natively), storyteller needs a small change to send several `image` fields.

```bash
curl https://$ENDPOINT_ID.api.runpod.ai/v1/images/edits -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -F prompt="Daniel from image 1 kneels in the rain outside the factory from image 2, manga panel, heavy ink" \
  -F size=768x1344 -F image=@daniel.png -F image=@factory.png | jq -r '.data[0].b64_json' | base64 -d > panel.png
```

## Music: ACE-Step 1.5 (same server)

`POST /v1/inference/{model}` takes DeepInfra's ACE-Step body (`{prompt, lyrics?, duration?, seed?, bpm?, keyscale?}`, the
model in the path is ignored) and answers `{"audio": "<base64 mp3>"}`. It runs the official ACE-Step 1.5 turbo graph
(`music.py`: 8 steps, cfg 1) in the same ComfyUI, so storyteller's *Music generation: LOCAL* needs no second server.
Model files (ComfyUI `models` or `extra_model_paths.yaml`), names overridable with `ACE_UNET` / `ACE_CLIP1` / `ACE_CLIP2` / `ACE_VAE`:
`diffusion_models/acestep_v1.5_turbo.safetensors`, `text_encoders/qwen_0.6b_ace15.safetensors`,
`text_encoders/qwen_1.7b_ace15.safetensors`, `vae/ace_1.5_vae.safetensors`
(from [Comfy-Org/ace_step_1.5_ComfyUI_files](https://huggingface.co/Comfy-Org/ace_step_1.5_ComfyUI_files)). Music only needs
ComfyUI up, not the Klein warm-up; `MUSIC_TIMEOUT` (900 s) per score.

## Video: Wan 2.2 14B image-to-video (same server)

`POST /v1/videos/generations` takes JSON `{prompt, image, size?, seconds?, seed?, steps?, negative_prompt?}` (`image` as
base64 / data URI / URL, or a multipart file) and answers `{"data": [{"b64_json": "<mp4>"}], "fps": 16, "frames": 49, "seconds": 3.062}`.
The image is frame 0 of the clip. It runs the official *Wan2.2 14B I2V* graph with the LightX2V 4-step LoRAs (`video.py`:
high-noise expert for steps 0–2, low-noise for 2–4, cfg 1, shift 5) in the same ComfyUI; storyteller's *Add animations* uses it.
Default size `480x832`, 3 s = 49 frames at 16 fps (Wan wants 4n+1 frames). `VIDEO_TIMEOUT` (1800 s) per clip.
Model files, names overridable with `WAN_UNET_HIGH` / `WAN_UNET_LOW` / `WAN_CLIP` / `WAN_VAE` / `WAN_LORA_HIGH` / `WAN_LORA_LOW`
(from [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged)):
`diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors`, `diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors`,
`text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `vae/wan_2.1_vae.safetensors`,
`loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors`, `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors`.
Without the LoRAs (`WAN_LORA_HIGH=` `WAN_LORA_LOW=`) use `WAN_STEPS=20 WAN_CFG=3.5`.

## Settings (env)

| Var | Default | |
|---|---|---|
| `KLEIN_STEPS` / `KLEIN_CFG` / `KLEIN_SAMPLER` | 4 / 1 / euler | distilled-template settings |
| `KLEIN_REF_MEGAPIXELS` / `KLEIN_REF_UPSCALE` | 1 / nearest-exact | how references are scaled before encoding, as in the template |
| `KLEIN_MAX_REFS` / `MAX_N` | 4 / 4 | limits per request |
| `JOB_TIMEOUT` | 300 | seconds per image |
| `WARMUP` | 1 | load the models before reporting healthy |

## Test locally (no GPU)

`python tests/test_server.py` runs the API against a fake ComfyUI (needs `fastapi httpx python-multipart requests`).
