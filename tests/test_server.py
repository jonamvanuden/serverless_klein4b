"""Runs the API against a fake ComfyUI HTTP server (no GPU).  python tests/test_server.py"""
import base64, io, json, os, sys, tempfile, threading, http.server, urllib.parse

tmp = tempfile.mkdtemp()
os.environ.update(COMFY_URL="http://127.0.0.1:18189", COMFY_INPUT_DIR=f"{tmp}/in", POLL_INTERVAL="0.01",
                  KLEIN_NO_WARMUP_THREAD="1", JOB_TIMEOUT="5")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PNG = b"\x89PNG\r\n\x1a\nFAKE"
seen = {"prompts": [], "inputs_at_queue": []}
mode = {"fail": False, "audio": False, "video": False}
MP3 = b"ID3FAKEMP3"
MP4 = b"\x00\x00\x00\x18ftypmp42FAKE"


class Fake(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/system_stats": return self._json(200, {})
        if self.path.startswith("/history/"):
            if mode["fail"]:
                return self._json(200, {"p": {"status": {"status_str": "error", "completed": False,
                    "messages": [["execution_error", {"exception_message": "CUDA out of memory"}]]}, "outputs": {}}})
            if mode["video"]:  # SaveVideo reports its file under "images" (with animated: true)
                return self._json(200, {"p": {"status": {"status_str": "success", "completed": True},
                    "outputs": {"save": {"images": [{"filename": "wan_00001_.mp4", "subfolder": "video", "type": "output"}], "animated": [True]}}}})
            if mode["audio"]:
                return self._json(200, {"p": {"status": {"status_str": "success", "completed": True},
                    "outputs": {"save": {"audio": [{"filename": "ace_00001_.mp3", "subfolder": "music", "type": "output"}]}}}})
            return self._json(200, {"p": {"status": {"status_str": "success", "completed": True},
                "outputs": {"save": {"images": [{"filename": "klein_00001_.png", "subfolder": "", "type": "output"}]}}}})
        if self.path.startswith("/view"):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if mode["video"]:
                assert q["filename"] == ["wan_00001_.mp4"] and q["subfolder"] == ["video"]
                self.send_response(200); self.send_header("Content-Type", "video/mp4"); self.end_headers(); return self.wfile.write(MP4)
            if mode["audio"]:
                assert q["filename"] == ["ace_00001_.mp3"] and q["subfolder"] == ["music"]
                self.send_response(200); self.send_header("Content-Type", "audio/mpeg"); self.end_headers(); return self.wfile.write(MP3)
            assert q["filename"] == ["klein_00001_.png"]
            self.send_response(200); self.send_header("Content-Type", "image/png"); self.end_headers(); return self.wfile.write(PNG)
    def do_POST(self):
        g = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
        seen["prompts"].append(g)
        # the reference files must exist in ComfyUI's input folder while the prompt runs
        seen["inputs_at_queue"].append(sorted(os.listdir(f"{tmp}/in")) if os.path.isdir(f"{tmp}/in") else [])
        self._json(200, {"prompt_id": "p"})


srv = http.server.HTTPServer(("127.0.0.1", 18189), Fake)
threading.Thread(target=srv.serve_forever, daemon=True).start()

import server, workflow
from fastapi.testclient import TestClient

c = TestClient(server.app)

# 0. starting up: /ping says 204 and calls get a clear 503
assert c.get("/ping").status_code == 204
r = c.post("/v1/images/generations", json={"prompt": "x"})
assert r.status_code == 503 and r.json()["error"]["type"] == "server_error", r.text
server.warm_up()  # waits for (fake) ComfyUI and runs the 1-step warm-up render
assert c.get("/ping").status_code == 200
warm = seen["prompts"].pop()
assert warm["sigmas"]["inputs"]["steps"] == 1 and warm["latent"]["inputs"]["width"] == 512

# 1. text to image, DeepInfra path, storyteller's exact body
body = {"model": "flux2-klein-4b", "prompt": "manga panel, a lighthouse", "size": "768x1344", "n": 1, "response_format": "b64_json"}
r = c.post("/v1/openai/images/generations", json=body)
assert r.status_code == 200, r.text
d = r.json()
assert base64.b64decode(d["data"][0]["b64_json"]) == PNG and isinstance(d["created"], int)
g = seen["prompts"].pop()
assert g["latent"]["inputs"]["width"] == 768 and g["latent"]["inputs"]["height"] == 1344
assert g["sigmas"]["inputs"] == {"steps": 4, "width": 768, "height": 1344}
assert g["guider"]["inputs"]["cfg"] == 1 and g["sampler"]["inputs"]["sampler_name"] == "euler"
assert g["unet"]["inputs"]["unet_name"] == "flux-2-klein-4b.safetensors"
assert g["clip"]["inputs"] == {"clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"}
assert g["neg"]["class_type"] == "ConditioningZeroOut" and g["neg"]["inputs"]["conditioning"] == ["pos", 0]
assert g["guider"]["inputs"]["positive"] == ["pos", 0] and g["guider"]["inputs"]["negative"] == ["neg", 0]
assert not any(k.startswith("ref") for k in g)

# 2. edit with ONE image, multipart, the way storyteller sends its model sheet today
files = [("image", ("reference.png", io.BytesIO(b"SHEET"), "image/png"))]
form = {"model": "flux2-klein-4b", "prompt": "draw Daniel kneeling", "size": "768x1344", "n": "1", "response_format": "b64_json"}
r = c.post("/v1/images/edits", data=form, files=files)
assert r.status_code == 200, r.text
g = seen["prompts"].pop()
assert g["ref1_load"]["class_type"] == "LoadImage" and "ref2_load" not in g
assert g["ref1_scale"]["inputs"]["megapixels"] == 1 and g["ref1_enc"]["inputs"]["pixels"] == ["ref1_scale", 0]
assert g["ref1_pos"]["inputs"] == {"conditioning": ["pos", 0], "latent": ["ref1_enc", 0]}
assert g["ref1_neg"]["inputs"] == {"conditioning": ["neg", 0], "latent": ["ref1_enc", 0]}
assert g["guider"]["inputs"]["positive"] == ["ref1_pos", 0] and g["guider"]["inputs"]["negative"] == ["ref1_neg", 0]
assert g["latent"]["inputs"]["width"] == 768  # requested size, not the reference's size
assert seen["inputs_at_queue"][-1] == [g["ref1_load"]["inputs"]["image"]]
assert os.listdir(f"{tmp}/in") == []  # uploads cleaned up afterwards

# 3. FOUR references, chained in order (image 1..4), repeated field + image[]
files = [("image", (f"r{i}.png", io.BytesIO(f"IMG{i}".encode()), "image/png")) for i in (1, 2)] + \
        [("image[]", (f"r{i}.png", io.BytesIO(f"IMG{i}".encode()), "image/png")) for i in (3, 4)]
r = c.post("/v1/images/edits", data={"prompt": "Daniel (image 1), Father (image 2) in the factory (image 3), style of image 4", "size": "1344x768"}, files=files)
assert r.status_code == 200, r.text
g = seen["prompts"].pop()
for i in range(1, 5):
    prev = "pos" if i == 1 else f"ref{i-1}_pos"
    assert g[f"ref{i}_pos"]["inputs"]["conditioning"] == [prev, 0]
    assert g[f"ref{i}_neg"]["inputs"]["conditioning"] == ["neg" if i == 1 else f"ref{i-1}_neg", 0]
assert g["guider"]["inputs"]["positive"] == ["ref4_pos", 0] and g["guider"]["inputs"]["negative"] == ["ref4_neg", 0]
assert len(seen["inputs_at_queue"][-1]) == 4
# the uploaded bytes landed in the right order
names = [g[f"ref{i}_load"]["inputs"]["image"] for i in range(1, 5)]
assert len(set(names)) == 4

# 4. five references is too many; edits without an image are refused
files = [("image", (f"r{i}.png", io.BytesIO(b"x"), "image/png")) for i in range(5)]
r = c.post("/v1/images/edits", data={"prompt": "p"}, files=files)
assert r.status_code == 400 and "at most 4" in r.json()["error"]["message"]
assert c.post("/v1/images/edits", data={"prompt": "p"}).status_code == 400

# 5. JSON edits with base64 / data URI, n=2 gives 2 images with consecutive seeds, url format
b64 = base64.b64encode(b"REF").decode()
r = c.post("/v1/images/edits", json={"prompt": "p", "image": [b64, "data:image/png;base64," + b64], "n": 2, "seed": 7, "response_format": "url"})
assert r.status_code == 200, r.text
assert [x["url"][:22] for x in r.json()["data"]] == ["data:image/png;base64,"] * 2
g2, g1 = seen["prompts"].pop(), seen["prompts"].pop()
assert (g1["noise"]["inputs"]["noise_seed"], g2["noise"]["inputs"]["noise_seed"]) == (7, 8)

# 6. bad input -> 400, ComfyUI failure -> 500 with the reason
assert c.post("/v1/images/generations", json={"prompt": ""}).status_code == 400
assert c.post("/v1/images/generations", json={"prompt": "p", "size": "big"}).status_code == 400
assert c.post("/v1/images/generations", json={"prompt": "p", "n": 9}).status_code == 400
mode["fail"] = True
r = c.post("/v1/images/generations", json={"prompt": "p"})
assert r.status_code == 500 and "CUDA out of memory" in r.json()["error"]["message"], r.text
mode["fail"] = False

# 7. sizes: rounded to 16 and clamped; models list
assert workflow.parse_size("770x1340") == (768, 1344)
assert workflow.parse_size("100x5000") == (256, 2048)
assert workflow.parse_size(None) == (1024, 1024)
assert c.get("/v1/models").json()["data"][0]["id"] == "flux2-klein-4b"

# 8. music: DeepInfra's ACE-Step body (storyteller's exact request) -> base64 MP3 from the ACE-Step 1.5 graph
import music
mode["audio"] = True
body = {"prompt": "dark synthwave, tense, cinematic", "lyrics": "[instrumental]", "instrumental": True, "duration": 47, "response_format": "mp3"}
r = c.post("/v1/inference/ACE-Step/acestep-v15-xl-sft", json=body)
assert r.status_code == 200, r.text
assert base64.b64decode(r.json()["audio"]) == MP3 and r.json()["inference_status"]["cost"] == 0
g = seen["prompts"].pop()
assert g["encode"]["class_type"] == "TextEncodeAceStepAudio1.5"
assert g["encode"]["inputs"]["tags"] == "dark synthwave, tense, cinematic" and g["encode"]["inputs"]["lyrics"] == "[Instrumental]"
assert g["encode"]["inputs"]["duration"] == 47.0 and g["latent"]["inputs"]["seconds"] == 47.0
assert g["unet"]["inputs"]["unet_name"] == "acestep_v1.5_turbo.safetensors"
assert g["clip"]["inputs"] == {"clip_name1": "qwen_0.6b_ace15.safetensors", "clip_name2": "qwen_1.7b_ace15.safetensors", "type": "ace", "device": "default"}
assert g["sample"]["inputs"]["steps"] == 8 and g["sample"]["inputs"]["cfg"] == 1.0
assert g["save"]["class_type"] == "SaveAudioMP3"
# storyteller's fallback body without duration still works (60 s default); bad input is a 400, not a crash
assert c.post("/v1/inference/x", json={"prompt": "lofi", "lyrics": "[instrumental]", "response_format": "mp3"}).status_code == 200
assert seen["prompts"].pop()["latent"]["inputs"]["seconds"] == 60.0
assert c.post("/v1/inference/x", json={"prompt": ""}).status_code == 400
assert c.post("/v1/inference/x", json={"prompt": "p", "duration": 5000}).status_code == 400
assert c.post("/v1/inference/x", json={"prompt": "p", "keyscale": "H dur"}).status_code == 400
# a failed ComfyUI run gives the reason
mode["fail"] = True
r = c.post("/v1/inference/x", json={"prompt": "p", "duration": 10})
assert r.status_code == 500 and "CUDA out of memory" in r.json()["error"]["message"], r.text
mode["fail"] = False
mode["audio"] = False

# 9. video: Wan 2.2 14B image-to-video, storyteller's exact body -> base64 MP4, 3 s = 49 frames at 16 fps
import video
mode["video"] = True
start = base64.b64encode(b"PANEL").decode()
body = {"prompt": "her hair moves in the wind, rain falls", "image": "data:image/png;base64," + start, "size": "480x832", "seconds": 3, "seed": 5}
r = c.post("/v1/videos/generations", json=body)
assert r.status_code == 200, r.text
d = r.json()
assert base64.b64decode(d["data"][0]["b64_json"]) == MP4 and d["content_type"] == "video/mp4"
assert d["frames"] == 49 and d["fps"] == 16 and d["seconds"] == 3.062
g = seen["prompts"].pop()
assert g["start"]["class_type"] == "LoadImage" and seen["inputs_at_queue"][-1] == [g["start"]["inputs"]["image"]]
assert os.listdir(f"{tmp}/in") == []  # the start image is cleaned up afterwards
assert g["i2v"]["class_type"] == "WanImageToVideo" and g["i2v"]["inputs"]["start_image"] == ["start", 0]
assert (g["i2v"]["inputs"]["width"], g["i2v"]["inputs"]["height"], g["i2v"]["inputs"]["length"]) == (480, 832, 49)
assert g["high_unet"]["inputs"]["unet_name"] == "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
assert g["low_unet"]["inputs"]["unet_name"] == "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
assert g["high_lora"]["inputs"]["lora_name"].endswith("high_noise.safetensors") and g["high_shift"]["inputs"]["model"] == ["high_lora", 0]
assert g["clip"]["inputs"] == {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}
hi, lo = g["sample_high"]["inputs"], g["sample_low"]["inputs"]
assert hi["model"] == ["high_shift", 0] and lo["model"] == ["low_shift", 0]
assert (hi["steps"], hi["cfg"], hi["start_at_step"], hi["end_at_step"], hi["noise_seed"]) == (4, 1.0, 0, 2, 5)
assert lo["start_at_step"] == 2 and lo["latent_image"] == ["sample_high", 0] and lo["add_noise"] == "disable"
assert g["pos"]["inputs"]["text"] == body["prompt"] and g["video"]["inputs"]["fps"] == 16.0
assert g["save"]["class_type"] == "SaveVideo" and g["save"]["inputs"]["format"] == "mp4"
# multipart upload works too; frames are always 4n+1
r = c.post("/v1/videos/generations", data={"prompt": "p", "seconds": "2"}, files=[("image", ("s.png", io.BytesIO(b"S"), "image/png"))])
assert r.status_code == 200 and seen["prompts"].pop()["i2v"]["inputs"]["length"] == 33
assert video.frames_for(3) == 49 and video.parse_size("830x478") == (832, 480)
# bad input -> 400; no start image -> 400; ComfyUI failure -> 500 with the reason
assert c.post("/v1/videos/generations", json={"prompt": "p"}).status_code == 400
assert c.post("/v1/videos/generations", json={"prompt": "", "image": start}).status_code == 400
assert c.post("/v1/videos/generations", json={"prompt": "p", "image": start, "seconds": 30}).status_code == 400
assert c.post("/v1/videos/generations", json={"prompt": "p", "image": start, "size": "4000x4000"}).status_code == 400
mode["fail"] = True
r = c.post("/v1/videos/generations", json={"prompt": "p", "image": start})
assert r.status_code == 500 and "CUDA out of memory" in r.json()["error"]["message"], r.text
mode["fail"] = False
mode["video"] = False

print("ok: all server tests passed")
