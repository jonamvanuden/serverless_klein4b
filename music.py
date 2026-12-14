"""
ACE-Step 1.5 (turbo) music graph for ComfyUI, the graph of the official "ACE-Step 1.5 Music Generation" template
(split files): UNETLoader + DualCLIPLoader(ace) + VAELoader, TextEncodeAceStepAudio1.5, EmptyAceStep1.5LatentAudio,
ModelSamplingAuraFlow(3), KSampler 8 steps / cfg 1 / euler / simple, VAEDecodeAudio, SaveAudioMP3.

Model files (ComfyUI's models folders or extra_model_paths.yaml), names overridable with env:
  diffusion_models/acestep_v1.5_turbo.safetensors   ACE_UNET
  text_encoders/qwen_0.6b_ace15.safetensors         ACE_CLIP1
  text_encoders/qwen_1.7b_ace15.safetensors         ACE_CLIP2
  vae/ace_1.5_vae.safetensors                       ACE_VAE
"""
import os

UNET = os.environ.get("ACE_UNET", "acestep_v1.5_turbo.safetensors")
CLIP1 = os.environ.get("ACE_CLIP1", "qwen_0.6b_ace15.safetensors")
CLIP2 = os.environ.get("ACE_CLIP2", "qwen_1.7b_ace15.safetensors")
VAE = os.environ.get("ACE_VAE", "ace_1.5_vae.safetensors")
STEPS = int(os.environ.get("ACE_STEPS", "8"))
CFG = float(os.environ.get("ACE_CFG", "1"))
SHIFT = float(os.environ.get("ACE_SHIFT", "3"))
MAX_SECONDS = float(os.environ.get("ACE_MAX_SECONDS", "600"))
MODEL_ID = os.environ.get("ACE_MODEL_ID", "acestep-v15-turbo")

KEYSCALES = [f"{root} {q}" for q in ("major", "minor") for root in ("C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B")]


def build(tags: str, lyrics: str, seconds: float, seed: int, bpm: int = 120, keyscale: str = "C major",
          timesignature: str = "4", language: str = "en", steps: int | None = None) -> dict:
    """ComfyUI API-format graph: tags + lyrics -> one MP3 of `seconds`."""
    if not tags or not tags.strip():
        raise ValueError("prompt (style tags) is required")
    if not 1 <= seconds <= MAX_SECONDS:
        raise ValueError(f"duration must be 1..{MAX_SECONDS:.0f} seconds")
    if not 10 <= bpm <= 300:
        raise ValueError("bpm must be 10..300")
    if keyscale not in KEYSCALES:
        raise ValueError(f"keyscale must be one of: {', '.join(KEYSCALES)}")
    if timesignature not in ("2", "3", "4", "6"):
        raise ValueError("timesignature must be 2, 3, 4 or 6")
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "clip": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": CLIP1, "clip_name2": CLIP2, "type": "ace", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "sampling": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["unet", 0], "shift": SHIFT}},
        "encode": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
            "clip": ["clip", 0], "tags": tags, "lyrics": lyrics or "[Instrumental]", "seed": seed, "bpm": bpm,
            "duration": float(seconds), "timesignature": timesignature, "language": language, "keyscale": keyscale,
            "generate_audio_codes": True, "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9, "top_k": 0, "min_p": 0.0,
        }},
        "negative": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["encode", 0]}},
        "latent": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": float(seconds), "batch_size": 1}},
        "sample": {"class_type": "KSampler", "inputs": {
            "model": ["sampling", 0], "positive": ["encode", 0], "negative": ["negative", 0], "latent_image": ["latent", 0],
            "seed": seed, "steps": steps or STEPS, "cfg": CFG, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
        }},
        "decode": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveAudioMP3", "inputs": {"audio": ["decode", 0], "filename_prefix": "music/ace", "quality": "V0"}},
    }
