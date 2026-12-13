"""
Builds the ComfyUI API graph for FLUX.2 [klein] 4B distilled, exactly like the official
"Image Edit (Flux.2 Klein 4B Distilled)" and "Text to Image (Flux.2 Klein 4B Distilled)" templates:

  prompt ─ CLIPTextEncode ─┬─ positive ─ ReferenceLatent(ref1) ─ ... ─ ReferenceLatent(refN) ─┐
                           └─ ConditioningZeroOut ─ negative ─ ReferenceLatent(ref1) ─ ... ─────┤
  each ref: LoadImage ─ ImageScaleToTotalPixels(1 MP) ─ VAEEncode ─┘                           │
  EmptyFlux2LatentImage(w,h) + Flux2Scheduler(4 steps, w,h) + euler + CFGGuider(cfg 1) ────────┴─ SamplerCustomAdvanced ─ VAEDecode ─ SaveImage

Zero references is plain text-to-image. One difference from the edit template: the output size is
the requested size, not the size of reference 1 (a square portrait must still give a 768x1344 panel).
"""
import os

UNET = os.environ.get("KLEIN_UNET", "flux-2-klein-4b.safetensors")
CLIP = os.environ.get("KLEIN_CLIP", "qwen_3_4b.safetensors")
VAE = os.environ.get("KLEIN_VAE", "flux2-vae.safetensors")
STEPS = int(os.environ.get("KLEIN_STEPS", "4"))
CFG = float(os.environ.get("KLEIN_CFG", "1"))
SAMPLER = os.environ.get("KLEIN_SAMPLER", "euler")
REF_MEGAPIXELS = float(os.environ.get("KLEIN_REF_MEGAPIXELS", "1"))
REF_UPSCALE = os.environ.get("KLEIN_REF_UPSCALE", "nearest-exact")  # as in the template
MAX_REFS = int(os.environ.get("KLEIN_MAX_REFS", "4"))
SAVE_PREFIX = "klein"


def build(prompt: str, width: int, height: int, seed: int, refs: list[str], steps: int | None = None) -> dict:
    """refs: file names already in ComfyUI's input folder, in order (image 1, image 2, ...)."""
    if len(refs) > MAX_REFS:
        raise ValueError(f"at most {MAX_REFS} reference images (got {len(refs)})")
    g: dict[str, dict] = {}

    def node(nid: str, cls: str, **inputs):
        g[nid] = {"class_type": cls, "inputs": inputs}
        return [nid, 0]

    model = node("unet", "UNETLoader", unet_name=UNET, weight_dtype="default")
    clip = node("clip", "CLIPLoader", clip_name=CLIP, type="flux2", device="default")
    vae = node("vae", "VAELoader", vae_name=VAE)
    pos = node("pos", "CLIPTextEncode", text=prompt, clip=clip)
    neg = node("neg", "ConditioningZeroOut", conditioning=pos)

    for i, name in enumerate(refs, 1):
        img = node(f"ref{i}_load", "LoadImage", image=name)
        scaled = node(f"ref{i}_scale", "ImageScaleToTotalPixels", image=img, upscale_method=REF_UPSCALE,
                      megapixels=REF_MEGAPIXELS, resolution_steps=1)
        latent = node(f"ref{i}_enc", "VAEEncode", pixels=scaled, vae=vae)
        pos = node(f"ref{i}_pos", "ReferenceLatent", conditioning=pos, latent=latent)
        neg = node(f"ref{i}_neg", "ReferenceLatent", conditioning=neg, latent=latent)

    guider = node("guider", "CFGGuider", model=model, positive=pos, negative=neg, cfg=CFG)
    sampler = node("sampler", "KSamplerSelect", sampler_name=SAMPLER)
    sigmas = node("sigmas", "Flux2Scheduler", steps=steps or STEPS, width=width, height=height)
    empty = node("latent", "EmptyFlux2LatentImage", width=width, height=height, batch_size=1)
    noise = node("noise", "RandomNoise", noise_seed=seed)
    out = node("sample", "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas, latent_image=empty)
    image = node("decode", "VAEDecode", samples=out, vae=vae)
    node("save", "SaveImage", images=image, filename_prefix=SAVE_PREFIX)
    return g


def parse_size(size: str | None, default=(1024, 1024)) -> tuple[int, int]:
    """'768x1344' -> (768, 1344), rounded to multiples of 16 (Flux.2 latents) and kept in 256..2048."""
    if not size or size == "auto":
        return default
    try:
        w, h = (int(float(x)) for x in str(size).lower().replace("*", "x").split("x"))
    except ValueError:
        raise ValueError(f"size must look like 768x1344 (got {size!r})")
    fit = lambda v: max(256, min(2048, round(v / 16) * 16))
    return fit(w), fit(h)
