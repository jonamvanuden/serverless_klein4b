# FLUX.2 [klein] 4B behind an OpenAI/DeepInfra-style image API, for a RunPod LOAD BALANCING serverless endpoint.
# Same base, torch and ComfyUI as serverless_longcat: CUDA 12.8 / cu128 torch -> works on RTX 5090 (Blackwell).
FROM runpod/worker-comfyui:5.10.0-base

ARG PIP="python -m pip"
# ComfyUI version: the one the pod runs (Klein nodes are core: ReferenceLatent, Flux2Scheduler, EmptyFlux2LatentImage)
ARG COMFY_REF=v0.35.0

RUN printf 'torch==2.10.0\ntorchvision==0.25.0\ntorchaudio==2.10.0\n' > /constraints.txt
ENV PIP_CONSTRAINT=/constraints.txt

RUN which python && python --version \
 && $PIP install --no-cache-dir torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128

RUN cd /comfyui && git fetch --quiet --depth 1 https://github.com/comfyanonymous/ComfyUI refs/tags/${COMFY_REF}:refs/tags/${COMFY_REF} \
 && git checkout --quiet -f ${COMFY_REF} \
 && $PIP install --no-cache-dir -r requirements.txt

# The HTTP server (no RunPod handler: load balancing endpoints talk to our server directly)
RUN $PIP install --no-cache-dir "fastapi>=0.110" "uvicorn[standard]>=0.29" "python-multipart>=0.0.9" requests

# Fail the BUILD if the core Klein nodes are missing from this ComfyUI version
RUN cd /comfyui && grep -rq "class ReferenceLatent" comfy_extras/ && grep -rq "Flux2Scheduler" comfy_extras/ \
 && grep -rq "EmptyFlux2LatentImage" comfy_extras/ || (echo "this ComfyUI has no FLUX.2 Klein nodes; raise COMFY_REF" && exit 1)

# Models live on the network volume; entrypoint.sh links /comfyui/models to them.
ENV PORT=80 PORT_HEALTH=80
COPY workflow.py music.py server.py /app/
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
EXPOSE 80
CMD ["/entrypoint.sh"]
