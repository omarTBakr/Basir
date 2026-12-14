# 49. GPU memory and the cold start, measured

2026-12-14. Two questions from the review: can the local Gemma use less GPU memory, now that the chat is on Claude?
And why does the Console take minutes to start? Both were measured on the laptop (RTX 4060, 8 GB).

## GPU memory: the context is not the cost

With the chat on Claude, Gemma (llama.cpp) only does the picture check ([30](30-smart-querying.md)) and stands in
when the cloud fails ([47](47-spoken-warnings-and-offline-answers.md)). It runs with an 8192-token context over two
slots (`--parallel 2`).

| Set-up | llama-server on the GPU |
| --- | --- |
| `--ctx-size 8192 --parallel 2` (as it is) | 3332 MiB |
| `--ctx-size 4096 --parallel 1` (one slot, the same 4096 tokens per request) | 3204 MiB |

One slot saves 128 MiB: Gemma 4 E4B's cache is small, and the weights are the cost. That is not worth losing the
second slot, so the settings stay as they were.

The other ways to save memory were ruled out earlier:
- Q4_0 is already the smallest usual quantisation.
- The smaller Gemma (E2B) said the wrong side for 3 of 14 objects ([24](24-ask-voice.md)).
- Moving layers to the CPU would push the picture check past its 1.5 s limit. Its median is 1.25 s, with 90 % of
  `scripts/bench_rerank.py`'s montage trials right.

The other GPU users, measured at the same time:

| Process | GPU memory |
| --- | --- |
| Basir's vision worker (SigLIP 2, Grounding DINO, OWLv2, SAM 2, Depth Anything V2, InsightFace) | 2780 MiB |
| Speech (Whisper + TTS) | 1240 MiB |
| llama-server (Gemma 4 E4B) | 3332 MiB |
| Total, with the desktop | 7.6 of 8 GB |

## The cold start: the Python environment on the USB drive

The Console's log after a reboot shows 2 min 24 s of silence before the GPU worker reports its models. Timing the
imports alone, with the files evicted from the page cache first:

| `import torch, transformers, insightface, cv2` | Cold |
| --- | --- |
| from `.venv` on the USB drive (NTFS, 7.7 GB) | 105 s (133 s right after boot) |
| from a copy on the laptop's disk | 3.8 s |

[`scripts/local_env.sh`](../scripts/local_env.sh) builds that copy from `uv.lock`, into `~/.cache/basir/venv`:
- The first run takes about 30 minutes, because uv's cache is on the USB drive too.
- After that, it only brings the copy up to date.
- Then `export UV_PROJECT_ENVIRONMENT=~/.cache/basir/venv` makes `uv run` use it. Add the line to `~/.zshrc` to keep
  it.

The project itself stays on the USB drive.

The model weights are already on the laptop's disk (`~/.cache/huggingface`), as are the keyframes
(`~/.local/share/basir`). The few seconds of Hugging Face Hub requests while the models load could be skipped with
`HF_HUB_OFFLINE=1`, but only once every model is downloaded, so it is not set by default.
