"""
Wan 2.2 14B image-to-video graph for ComfyUI, the graph of the official "Wan2.2 14B I2V" template with the
LightX2V 4-step LoRAs: two experts (high noise for the first half of the steps, low noise for the rest), each
UNETLoader -> LoraLoaderModelOnly -> ModelSamplingSD3(shift 5), CLIPLoader(umt5, wan), VAELoader(wan 2.1),
WanImageToVideo (start image), KSamplerAdvanced x2 (4 steps, cfg 1, euler/simple, split at step 2), VAEDecode,
CreateVideo (16 fps), SaveVideo (mp4/h264).

Model files (ComfyUI's models folders or extra_model_paths.yaml), names overridable with env:
  diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors     WAN_UNET_HIGH
  diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors      WAN_UNET_LOW
  text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors                  WAN_CLIP
  vae/wan_2.1_vae.safetensors                                           WAN_VAE
  loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors       WAN_LORA_HIGH  (empty = no LoRA)
  loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors        WAN_LORA_LOW   (empty = no LoRA)
Without the LoRAs set WAN_STEPS=20 and WAN_CFG=3.5 (the template's non-distilled settings).
"""
import os

UNET_HIGH = os.environ.get("WAN_UNET_HIGH", "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors")
UNET_LOW = os.environ.get("WAN_UNET_LOW", "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors")
CLIP = os.environ.get("WAN_CLIP", "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
VAE = os.environ.get("WAN_VAE", "wan_2.1_vae.safetensors")
LORA_HIGH = os.environ.get("WAN_LORA_HIGH", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors")
LORA_LOW = os.environ.get("WAN_LORA_LOW", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors")
STEPS = int(os.environ.get("WAN_STEPS", "4"))
CFG = float(os.environ.get("WAN_CFG", "1"))
SHIFT = float(os.environ.get("WAN_SHIFT", "5"))
FPS = int(os.environ.get("WAN_FPS", "16"))
MAX_SECONDS = float(os.environ.get("WAN_MAX_SECONDS", "6"))
MODEL_ID = os.environ.get("WAN_MODEL_ID", "wan2.2-i2v-14b")
DEFAULT_SIZE = os.environ.get("WAN_SIZE", "480x832")

# the template's negative prompt (Wan was trained with this Chinese one), plus the usual animation defects
NEGATIVE = os.environ.get(
    "WAN_NEGATIVE",
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
    "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走, "
    "morphing, melting, flicker, photorealistic, 3d render, text, watermark",
)


def frames_for(seconds: float, fps: int = FPS) -> int:
    """Wan wants 4n+1 frames: 3 s at 16 fps -> 49."""
    n = max(1, round(seconds * fps / 4))
    return 4 * n + 1


def parse_size(size: str | None) -> tuple[int, int]:
    s = (size or DEFAULT_SIZE).lower().replace("*", "x")
    try:
        w, h = (int(v) for v in s.split("x"))
    except ValueError:
        raise ValueError(f"size must look like 480x832 (got {size!r})")
    w, h = round(w / 16) * 16, round(h / 16) * 16
    if not (256 <= w <= 1280 and 256 <= h <= 1280):
        raise ValueError("size must be 256..1280 on each side")
    return w, h


def _expert(prefix: str, unet: str, lora: str, graph: dict) -> list:
    graph[f"{prefix}_unet"] = {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}}
    model = [f"{prefix}_unet", 0]
    if lora:
        graph[f"{prefix}_lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model, "lora_name": lora, "strength_model": 1.0}}
        model = [f"{prefix}_lora", 0]
    graph[f"{prefix}_shift"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": model, "shift": SHIFT}}
    return [f"{prefix}_shift", 0]


def build(prompt: str, image_name: str, width: int, height: int, seconds: float, seed: int,
          negative: str | None = None, steps: int | None = None) -> dict:
    """ComfyUI API-format graph: start image + motion prompt -> one MP4 of about `seconds`."""
    if not prompt or not prompt.strip():
        raise ValueError("prompt is required")
    if not 0.5 <= seconds <= MAX_SECONDS:
        raise ValueError(f"seconds must be 0.5..{MAX_SECONDS:g}")
    steps = steps or STEPS
    if not 2 <= steps <= 60:
        raise ValueError("steps must be 2..60")
    split = steps // 2
    g: dict = {}
    high = _expert("high", UNET_HIGH, LORA_HIGH, g)
    low = _expert("low", UNET_LOW, LORA_LOW, g)
    g.update({
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "wan", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": prompt}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": negative or NEGATIVE}},
        "start": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "i2v": {"class_type": "WanImageToVideo", "inputs": {
            "positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0], "start_image": ["start", 0],
            "width": width, "height": height, "length": frames_for(seconds), "batch_size": 1,
        }},
        "sample_high": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": high, "add_noise": "enable", "noise_seed": seed, "steps": steps, "cfg": CFG,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["i2v", 0], "negative": ["i2v", 1],
            "latent_image": ["i2v", 2], "start_at_step": 0, "end_at_step": split, "return_with_leftover_noise": "enable",
        }},
        "sample_low": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": low, "add_noise": "disable", "noise_seed": seed, "steps": steps, "cfg": CFG,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["i2v", 0], "negative": ["i2v", 1],
            "latent_image": ["sample_high", 0], "start_at_step": split, "end_at_step": 10000, "return_with_leftover_noise": "disable",
        }},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample_low", 0], "vae": ["vae", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "fps": float(FPS)}},
        "save": {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": "video/wan", "format": "mp4", "codec": "h264"}},
    })
    return g
