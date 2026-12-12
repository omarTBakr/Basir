# Basir's speech service: Whisper large-v3-turbo for speech to text (GPU when it
# has room, else CPU), tiny-voca and Piper voices for text to speech, Silero VAD.
#
# Copied from notebookllm-minus (see README.md). The difference: Basir's stack runs
# on the native Docker Engine with the NVIDIA runtime, so the image carries the CUDA
# libraries faster-whisper needs (the `cuda` uv group) and Whisper uses the GPU.
#
# Build context is speech/ alone. Models are not in the image: they download into the
# `speech-models` volume on first start (about 2 GB) and are checked against
# catalog.py's pinned SHA-256s.

ARG PYTHON_IMAGE=python:3.12-slim

FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
# Runtime and CUDA libraries; not the test tools.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-default-groups --group cuda

FROM ${PYTHON_IMAGE}
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY speech_service ./speech_service
# CTranslate2 finds cuBLAS and cuDNN through the loader path; the NVIDIA runtime
# supplies the driver.
ENV PATH=/app/.venv/bin:$PATH \
    LD_LIBRARY_PATH=/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib \
    PYTHONUNBUFFERED=1 \
    SPEECH_MODELS_DIR=/models \
    HF_HUB_DISABLE_TELEMETRY=1
EXPOSE 8000
CMD ["python", "-m", "speech_service.app"]
