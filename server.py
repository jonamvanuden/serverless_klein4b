"""
OpenAI/DeepInfra-compatible image API for FLUX.2 [klein] 4B, running ComfyUI in the same worker.
Made for a RunPod *load balancing* serverless endpoint (requests go straight to this server).

  GET  /ping                          204 while starting, 200 when ComfyUI is up and the models are warm
  GET  /v1/models                     the one model this worker serves
  POST /v1/images/generations         JSON  {prompt, size?, n?, seed?, response_format?, steps?}  (text to image)
  POST /v1/openai/images/generations  same (DeepInfra's path)
  POST /v1/images/edits               multipart: image (1-4 files, repeat the field or use image[]), prompt, size?, n?, seed?
                                      or JSON with "image": base64 / data URI / URL, or a list of them
  POST /v1/openai/images/edits        same
  POST /v1/videos/generations        video, Wan 2.2 14B image-to-video: JSON {prompt, image (base64 / data URI / URL), size?,
                                      seconds?, seed?, steps?, negative_prompt?}  ->  {"data": [{"b64_json": "<mp4>"}], ...} (video.py)
  POST /v1/inference/{model}          music, DeepInfra's ACE-Step API: JSON {prompt (style tags), lyrics?, duration?, seed?,
                                      bpm?, keyscale?, response_format?}  ->  {"audio": "<base64 mp3>"} (ACE-Step 1.5 turbo, music.py)

Response (like DeepInfra/OpenAI): {"created": <unix>, "data": [{"b64_json": "<png>"}]}
With response_format=url the image comes back as a data: URI in "url" (there is no file host).
Errors: {"error": {"message": ..., "type": ...}} with 4xx/5xx.
"""
import asyncio
import base64
import binascii
import os
import random
import threading
import time
import uuid

import requests
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

import music
import video
import workflow

COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
INPUT_DIR = os.environ.get("COMFY_INPUT_DIR", "/comfyui/input")
JOB_TIMEOUT = float(os.environ.get("JOB_TIMEOUT", "300"))
MUSIC_TIMEOUT = float(os.environ.get("MUSIC_TIMEOUT", "900"))
VIDEO_TIMEOUT = float(os.environ.get("VIDEO_TIMEOUT", "1800"))
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "0.25"))
COMFY_START_TIMEOUT = float(os.environ.get("COMFY_START_TIMEOUT", "900"))
WARMUP = os.environ.get("WARMUP", "1") != "0"
MAX_N = int(os.environ.get("MAX_N", "4"))
MODEL_ID = os.environ.get("MODEL_ID", "flux2-klein-4b")
COMFY_LOG = "/tmp/comfyui.log"
FETCH_TIMEOUT = 60

app = FastAPI(title="serverless_klein4b")
state = {"ready": False, "error": None}


class ApiError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind


@app.exception_handler(ApiError)
async def _api_error(_req, e: ApiError):
    return JSONResponse({"error": {"message": e.message, "type": e.kind}}, status_code=e.status)


# ---------- ComfyUI ----------

def comfy_log_tail(n=40):
    try:
        with open(COMFY_LOG, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


def comfy_up() -> bool:
    try:
        return requests.get(f"{COMFY}/system_stats", timeout=5).ok
    except requests.RequestException:
        return False


def run_graph(graph: dict, kind: str | tuple = "images", timeout: float | None = None) -> bytes:
    """Queue one prompt, wait for it, return the first saved output file: an image (PNG), with kind="audio" the audio
    file, with a tuple the first output under any of those keys (SaveVideo reports its file under "images" or "videos")."""
    kinds = (kind,) if isinstance(kind, str) else tuple(kind)
    r = requests.post(f"{COMFY}/prompt", json={"prompt": graph, "client_id": str(uuid.uuid4())}, timeout=30)
    if not r.ok:
        raise ApiError(500, f"ComfyUI rejected the workflow ({r.status_code}): {r.text[:1500]}", "server_error")
    pid = r.json()["prompt_id"]
    limit = timeout or JOB_TIMEOUT
    deadline = time.time() + limit
    while time.time() < deadline:
        h = requests.get(f"{COMFY}/history/{pid}", timeout=30)
        entry = h.json().get(pid) if h.ok else None
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                msgs = [m[1].get("exception_message", "") for m in status.get("messages", []) if m and m[0] == "execution_error"]
                raise ApiError(500, "generation failed: " + ("; ".join(filter(None, msgs)) or "see worker log"), "server_error")
            for out in entry.get("outputs", {}).values():
                for img in [f for k in kinds for f in out.get(k, [])]:
                    v = requests.get(f"{COMFY}/view", params={"filename": img["filename"], "subfolder": img.get("subfolder", ""), "type": img.get("type", "output")}, timeout=60)
                    if v.ok:
                        return v.content
            if status.get("completed"):
                raise ApiError(500, "ComfyUI finished without " + ("audio" if kinds == ("audio",) else "a video" if "videos" in kinds else "an image"), "server_error")
        time.sleep(POLL_INTERVAL)
    raise ApiError(504, f"generation timed out after {limit:.0f}s", "server_error")


def generate(prompt: str, size: str | None, n: int, seed: int | None, refs: list[bytes], steps: int | None) -> list[bytes]:
    if not state["ready"]:
        raise ApiError(503, state["error"] or "worker is still starting", "server_error")
    if not prompt or not prompt.strip():
        raise ApiError(400, "prompt is required")
    try:
        w, h = workflow.parse_size(size)
    except ValueError as e:
        raise ApiError(400, str(e))
    if not 1 <= n <= MAX_N:
        raise ApiError(400, f"n must be 1..{MAX_N}")
    if len(refs) > workflow.MAX_REFS:
        raise ApiError(400, f"at most {workflow.MAX_REFS} reference images (got {len(refs)})")
    names = []
    try:
        os.makedirs(INPUT_DIR, exist_ok=True)
        for data in refs:
            name = f"ref_{uuid.uuid4().hex}.png"
            with open(os.path.join(INPUT_DIR, name), "wb") as f:
                f.write(data)
            names.append(name)
        base = seed if seed is not None else random.randrange(2**48)
        return [run_graph(workflow.build(prompt, w, h, base + i, names, steps)) for i in range(n)]
    finally:
        for name in names:
            try:
                os.remove(os.path.join(INPUT_DIR, name))
            except OSError:
                pass


def warm_up():
    """Start-up: wait for ComfyUI, then load the models with one tiny render so the first real call is fast."""
    deadline = time.time() + COMFY_START_TIMEOUT
    while not comfy_up():
        if time.time() > deadline:
            state["error"] = "ComfyUI did not start. " + comfy_log_tail()
            print("[klein]", state["error"], flush=True)
            return
        time.sleep(1)
    if WARMUP:
        t = time.time()
        try:
            run_graph(workflow.build("warm up", 512, 512, 1, [], steps=1))
            print(f"[klein] models warm in {time.time() - t:.1f}s", flush=True)
        except Exception as e:  # stay up: a bad warm-up must not hide the real error from callers
            state["error"] = f"warm-up failed: {getattr(e, 'message', e)}"
            print("[klein]", state["error"], flush=True)
            return
    state["ready"] = True
    print("[klein] ready", flush=True)


@app.on_event("startup")
async def _startup():
    if os.environ.get("KLEIN_NO_WARMUP_THREAD") != "1":
        threading.Thread(target=warm_up, daemon=True).start()


# ---------- request parsing ----------

def decode_image(value) -> bytes:
    """Upload bytes, base64, data URI or http(s) URL -> bytes."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    s = str(value).strip()
    if s.startswith(("http://", "https://")):
        r = requests.get(s, timeout=FETCH_TIMEOUT)
        if not r.ok:
            raise ApiError(400, f"could not download image: HTTP {r.status_code}")
        return r.content
    if s.startswith("data:"):
        s = s.split(",", 1)[-1]
    try:
        return base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(400, "image must be a file upload, base64, a data URI or a URL")


def as_int(v, name, default=None):
    if v is None or v == "":
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        raise ApiError(400, f"{name} must be an integer")


async def read_body(request: Request) -> tuple[dict, list[bytes]]:
    """JSON or multipart/form-data -> (fields, reference images in order)."""
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("multipart/") or ctype.startswith("application/x-www-form-urlencoded"):
        form = await request.form()
        fields = {k: v for k, v in form.items() if isinstance(v, str)}
        refs = []
        keys = ["image", "image[]"] + [f"image_{i}" for i in range(1, 9)] + [f"image{i}" for i in range(1, 9)]
        for key in keys:
            for v in form.getlist(key):
                refs.append(await v.read() if hasattr(v, "read") else decode_image(v))
        return fields, refs
    try:
        body = await request.json()
    except Exception:
        raise ApiError(400, "send JSON or multipart/form-data")
    if not isinstance(body, dict):
        raise ApiError(400, "JSON body must be an object")
    imgs = body.get("image", body.get("images", []))
    imgs = imgs if isinstance(imgs, list) else [imgs] if imgs else []
    return body, [decode_image(i) for i in imgs]


def respond(images: list[bytes], fmt: str | None):
    data = []
    for img in images:
        b64 = base64.b64encode(img).decode()
        data.append({"url": f"data:image/png;base64,{b64}"} if fmt == "url" else {"b64_json": b64})
    return {"created": int(time.time()), "data": data}


async def handle(request: Request, edits: bool):
    fields, refs = await read_body(request)
    if edits and not refs:
        raise ApiError(400, "edits need at least one image")
    if not edits:
        refs = []
    images = await asyncio.to_thread(
        generate,
        str(fields.get("prompt", "")),
        fields.get("size"),
        as_int(fields.get("n"), "n", 1),
        as_int(fields.get("seed"), "seed"),
        refs,
        as_int(fields.get("steps", fields.get("num_inference_steps")), "steps"),
    )
    return respond(images, fields.get("response_format"))


# ---------- routes ----------

@app.get("/ping")
async def ping():
    if state["ready"]:
        return {"status": "healthy"}
    if state["error"]:
        return JSONResponse({"status": "error", "error": state["error"]}, status_code=500)
    return Response(status_code=204)  # initializing


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "self"}]}


@app.post("/v1/images/generations")
@app.post("/v1/openai/images/generations")
async def generations(request: Request):
    return await handle(request, edits=False)


@app.post("/v1/images/edits")
@app.post("/v1/openai/images/edits")
async def image_edits(request: Request):
    return await handle(request, edits=True)


# ---------- music (ACE-Step 1.5 turbo) ----------

def compose(fields: dict) -> bytes:
    """One MP3 from style tags (+ lyrics). Needs ComfyUI up, not the Klein warm-up: music works even if images don't."""
    if not comfy_up():
        raise ApiError(503, "ComfyUI is not running", "server_error")
    seconds = fields.get("duration", fields.get("seconds", 60))
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        raise ApiError(400, "duration must be a number of seconds")
    seed = as_int(fields.get("seed"), "seed")
    lyrics = str(fields.get("lyrics") or "")
    if fields.get("instrumental") is True or lyrics.strip().lower() in ("", "[instrumental]"):
        lyrics = "[Instrumental]"
    try:
        graph = music.build(
            str(fields.get("prompt") or fields.get("tags") or ""),
            lyrics,
            seconds,
            seed if seed is not None else random.randrange(2**48),
            bpm=as_int(fields.get("bpm"), "bpm", 120),
            keyscale=str(fields.get("keyscale") or "C major"),
            timesignature=str(fields.get("timesignature") or "4"),
            language=str(fields.get("language") or "en"),
            steps=as_int(fields.get("steps"), "steps"),
        )
    except ValueError as e:
        raise ApiError(400, str(e))
    return run_graph(graph, kind="audio", timeout=MUSIC_TIMEOUT)


@app.post("/v1/inference/{model:path}")
async def inference(model: str, request: Request):
    try:
        fields = await request.json()
    except Exception:
        raise ApiError(400, "send JSON: {prompt, lyrics?, duration?}")
    if not isinstance(fields, dict):
        raise ApiError(400, "send a JSON object")
    audio = await asyncio.to_thread(compose, fields)
    return {"audio": base64.b64encode(audio).decode(), "content_type": "audio/mpeg", "model": music.MODEL_ID,
            "inference_status": {"status": "succeeded", "cost": 0}}


# ---------- video (Wan 2.2 14B image-to-video) ----------

def animate(fields: dict, image: bytes) -> bytes:
    """One MP4 from a start image + motion prompt. Like music it needs ComfyUI up, not the Klein warm-up."""
    if not comfy_up():
        raise ApiError(503, "ComfyUI is not running", "server_error")
    seconds = fields.get("seconds", fields.get("duration", 3))
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        raise ApiError(400, "seconds must be a number")
    seed = as_int(fields.get("seed"), "seed")
    try:
        w, h = video.parse_size(fields.get("size"))
    except ValueError as e:
        raise ApiError(400, str(e))
    os.makedirs(INPUT_DIR, exist_ok=True)
    name = f"start_{uuid.uuid4().hex}.png"
    path = os.path.join(INPUT_DIR, name)
    try:
        with open(path, "wb") as f:
            f.write(image)
        try:
            graph = video.build(str(fields.get("prompt") or ""), name, w, h, seconds,
                                seed if seed is not None else random.randrange(2**48),
                                negative=str(fields.get("negative_prompt") or "") or None,
                                steps=as_int(fields.get("steps"), "steps"))
        except ValueError as e:
            raise ApiError(400, str(e))
        return run_graph(graph, kind=("videos", "images", "gifs"), timeout=VIDEO_TIMEOUT)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


@app.post("/v1/videos/generations")
@app.post("/v1/video/generations")
async def videos(request: Request):
    fields, imgs = await read_body(request)
    if not imgs:
        raise ApiError(400, "send the start image as \"image\" (base64, data URI, URL or a file upload)")
    clip = await asyncio.to_thread(animate, fields, imgs[0])
    seconds = float(fields.get("seconds", fields.get("duration", 3)) or 3)
    frames = video.frames_for(seconds)
    return {"created": int(time.time()), "model": video.MODEL_ID, "content_type": "video/mp4",
            "fps": video.FPS, "frames": frames, "seconds": round(frames / video.FPS, 3),
            "data": [{"b64_json": base64.b64encode(clip).decode()}]}
