# Speech service

Speech to text and text to speech for Basir's **Ask** feature, in Arabic and English.

- **Speech to text:** faster-whisper large-v3-turbo (pinned revision), plus an optional Arabic-dialect
  Whisper (`convert_arabic_whisper.sh`, about 3.2 GB once). Silero VAD cuts utterances.
  `WS /stt?lang=auto|ar|en` takes 16 kHz mono 16-bit PCM and sends `speech_start`, `partial` and
  `final` events (with the detected `lang`).
- **Text to speech:** tiny-voca (Arabic, default `tinyvoca-ar-assistant-f`) and Piper
  (English, default `piper-en-lessac`). `POST /tts {text, voice?, lang?}` streams raw PCM one
  sentence at a time (`X-Sample-Rate` header).
- `GET /health` (`loading` / `ready` / `error`, and where Whisper runs), `GET /voices`.

## Where it comes from

Copied from notebookllm-minus `speech/` at commit `cf7bc38` (2026-12-04), same owner and licence.
Changes here: the project name, a GPU-enabled `Dockerfile` (Basir's native Docker Engine has the
NVIDIA runtime) and a ruff section in `pyproject.toml`. Keep fixes in both copies until one of them
becomes a shared package.

## Run

Part of the stack's `voice` profile: `scripts/stack.sh up --voice` builds the image and serves it on
`127.0.0.1:18090`. Models download into the `speech-models` volume on first start (about 2 GB).

Without Docker, on the host GPU: `SPEECH_PORT=18090 speech/run-host.sh`.

Tests: `cd speech && uv run pytest` (they use fakes, no models).
