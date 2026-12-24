# 58 All Claude, and guidance that asks Claude about unsure looks

Two changes, both from the user's questions of 2026-12-15.

## The local Gemma is off

The chat had run on Claude Haiku 5.5 since docs/46. The local Gemma 4 E4B (llama.cpp, about 3.3 GB of the 8 GB GPU)
still ran for two jobs: the picture check (docs/30) and the answer when Claude could not be reached (docs/47). On the
day it was dropped, the picture check timed out at its 1.5 s limit on a plain "where is the mouse?".

The user's choice: **everything on Claude, Gemma off.**

- **The picture check** (`basir/query/rerank.py`, `ClaudeReranker`): the same numbered montage of the top crops and
  the same `picture-check` prompt, sent to `ANTHROPIC_MODEL` as an image block. It gives up after
  `QUERY_RERANK_CLOUD_TIMEOUT_S` (4 s) and never raises: a failure keeps the scored order, as before.
  `reranker_from` picks Claude when `LLM_PROVIDER=anthropic`.
- **No local fallback:** `LLM_FALLBACK_LOCAL` now defaults to `false`. With no internet, Basir says it cannot
  answer (`NO_LLM`) instead of falling back to Gemma.
- **The stack:** the llm service moved from the `voice` profile to its own, `local-llm`.
  - `scripts/stack.sh up --voice` starts speech only.
  - `up --voice --local-llm` also starts Gemma, for `LLM_PROVIDER=local` or the fallback.
  - The Console's status dots and `/api/ask/services` stop probing llama.cpp when it is not used
    (`basir.ask.uses_local_llm`).
- **The GPU:** the hand-over for a room build already skips a Gemma that is not running. Without it the GPU holds the
  worker and speech only.

**What now goes to the cloud** (docs/24): object crops, for the picture check and the same-object check below. Faces,
audio, positions and maps still never leave the laptop.

## Guidance: the unsure looks go to Claude

Docs/56 made guidance compare each live box with the object's stored picture (SigLIP 2) and count a box at 0.85 or
more as the object, wherever the colour-only pose put it. It never fired on the realme. In the 2026-12-15 "mouse"
guidance:
- The boxes scored 0.72–0.85.
- Four checks scored 0.88–0.93, but each came out as "seen" with no position: that frame had no depth reading at the
  box (the colour-only phone measures depth for some frames only), so the match was dropped.
- Every "found" came from the 3D check, with looks of 0.67.

### Measured on the phone's own frames

`scripts/eval_looks.py` crops the 228 sightings of the 16:46 home scan as guidance crops them. It pairs them:
- **same:** the same label within 0.3 m, from different keyframes;
- **other label:** another label at least 0.8 m away;
- **same label elsewhere:** the same label at least 0.8 m away.

It then compares three embeddings. The cosine ranges, p5–median–p95:

| Model | same (245) | other label (3000) | same label elsewhere (869) | best cut: precision / recall |
| --- | --- | --- | --- | --- |
| SigLIP 2 (today) | 0.79 – 0.91 – 0.97 | 0.61 – 0.73 – 0.84 | 0.71 – 0.83 – 0.93 | 0.895: 0.53 / 0.59 |
| DINOv2 small | 0.37 – 0.67 – 0.87 | 0.01 – 0.18 – 0.38 | 0.19 – 0.42 – 0.71 | 0.605: 0.62 / 0.66 |
| DINOv2 base | 0.34 – 0.65 – 0.86 | 0.03 – 0.18 – 0.38 | 0.18 – 0.40 – 0.72 | 0.58: 0.54 / 0.67 |

- **No embedding tells "this mouse" from "a mouse"** with a fixed cut. The same-label pairs overlap the same-object
  pairs for every model, and DINOv2 does not beat SigLIP enough to load another model.
  - Some "same label elsewhere" pairs are probably one object placed twice by a bad pose, so these numbers are a
    lower bound.
- **SigLIP stays.** Below about 0.72 a box is almost never the object, and at 0.85 or more it almost always is.

### What changed

- **The band in between goes to Claude** (`basir/guidance/looks.py`, `SameObject`, prompt `same-object`).
  - When the best box scores from `GUIDANCE_LOOKS_UNSURE` (0.72) up to `GUIDANCE_LOOKS_MIN` (0.85), Claude is shown
    the stored picture and that box and asked whether it is the same individual object.
  - At most one question per 2 s per guidance, with a 3 s limit. A yes counts as a looks match; no answer counts as
    a no.
  - `GUIDANCE_ASK_SAME=false` turns it off. It needs `LLM_PROVIDER=anthropic` and a key.
- **A looks match with no depth is placed along the camera ray** (`ray_point`): the ray through the box centre, as far
  from the camera as the object was expected (0.3–8 m). It is then found, and the arrows follow the picture, instead
  of the match being dropped.
- **The guidance end line** in the log says how often Claude was asked and how often it said yes.

## Still to measure

- **The realme live run:** ask for an object, walk to it, and read the log:
  - "Guide check … by its looks" lines;
  - "same-object check" lines with their time;
  - the end line's Claude count.
- **The cost:** a question while guiding can cost one image pair every 2 s at most, about 30 in a minute of searching.
  If that is too many, raise `ASK_EVERY_S`.
