# 28 Latency: "where is X?" heard in about 1 s

Before guidance (which adds detection and SAM 2 tracking on live frames) every step of a question was measured on the
running stack (RTX 4060 laptop, 8 GB) and the slow ones fixed **without adding GPU memory**: the GPU sits at 7.4 of 8 GB
(llama.cpp 4.07 GB, speech 1.24 GB, Basir's worker 1.9 GB), so nothing else can be loaded.

## Where the time went (2026-12-07, before)

| Step | Time |
|---|---|
| End of speech (the speech service waits for 0.6 s of silence) | 0.6 s |
| Whisper large-v3-turbo (GPU) | 0.23 s |
| LLM round 1: decide to call `find_object` (~25 tokens, prompt cache reuses ~455) | 0.45 s |
| SigLIP 2 text embedding + pgvector top 20 | 0.01 s |
| **Grounding DINO on 20 keyframes** | **1.35–1.5 s** (70 ms per frame, nearly all model time) |
| 3D placement: 5 SAM 2 masks (~100 ms each) + depth | 0.1–0.5 s |
| LLM round 2: the answer (~60 tokens/s) | 0.4 s |
| TTS, first audio (Piper / tiny-voca) | 0.25–0.4 s |
| **First question after a start** (Grounding DINO + SAM 2 loaded lazily; again after 10 idle minutes) | **20 s** |

A new question took 2.7 s through `/api/ask`; a voice question was heard 3.5–4 s after the speaker stopped.

## What changed

1. **Models resident and warm.** `PerceptionModel.warm()` loads Grounding DINO and SAM 2 and runs each once right after
   the worker reports ready (1.1 s, in the background); `MEMORY_IDLE_UNLOAD_S=0` keeps them (they were already counted
   in the 7.4 GB). First question after a start: **20 s → about 1.5 s** (like any other).
2. **"Let me look." / «لحظة، أبحث.»** is spoken as soon as a where-question's transcript arrives (spoken only: not in
   the answer text or history), and the page shows "Looking for …". `basir_ask_first_audio_seconds` measures it;
   `basir_ask_answer_audio_seconds` measures the answer's first sentence.
3. **One SAM 2 mask per question**, for the best candidate; the other four are placed from the central half of their
   box (grouping at 0.5 m does not need exact masks). The best one's mask is cached for the sighting picture.
4. **Two-stage detection** (`LOCATE_FIRST_K=8`, `LOCATE_CONFIDENT=0.5`): the 8 frames with the best prior
   (0.4·similarity + 0.2·recency, so recent frames are not pushed back) are detected first; the other 12 only if none
   of them scored ≥ 0.5.
5. **A where-question must search.** Gemma 4 E4B answered about half of Arabic where-questions ("وين الكرسي؟") with
   "I'll look for the chair now" or asked for the English name, without calling the tool (12 of 24 in a replay). For
   questions that `asks_where()` recognises (English, MSA, Egyptian, Levantine, Gulf) the first LLM round now uses
   `tool_choice: "required"`: 24 of 24 searched. Small talk keeps `auto`.

## Results

`scripts/eval_spatial.py --first-k 8` (MLflow `phase3-spatial`, fr1_room + fr1_desk, 10 labelled objects), both passes
from an empty detection cache:

| | Full (20 frames) | Two-stage (8, then 12) |
|---|---|---|
| Same best sighting as full | | **10 / 10** |
| Median position error | 11 cm | 11 cm |
| Directions within ±30° | 100 % | 100 % |
| Memory search, median | 1.57 s | **0.63 s** |
| Questions needing stage 2 | | 1 / 10 |

Through the running Console (`/api/ask`, never-asked phrases, models warm): **1.6 s** for the whole answer when stage 1
is conclusive, about 2.5 s when both stages run (or the object is not there); a repeated phrase 0.9–1.0 s.

Voice, measured from the moment the speaker stops (TTS-generated questions streamed into `/ws/ask` like the phone):

| | Before | After |
|---|---|---|
| Transcript | ~0.9 s | ~0.9 s |
| First thing heard ("Let me look.") | 3.5–4 s (the answer) | **~1.0 s** |
| The answer's first sentence | 3.5–4 s | **1.85–2.5 s** |

GPU memory with everything loaded: 7.40 of 8 GB (unchanged).

## Tried and not adopted

| Idea | Result |
|---|---|
| Batching Grounding DINO | batch 2 slower than batch 1 (1.51 vs 1.35 s for 20 frames); batch 4 out of memory |
| Smaller detector input | 384 px: 0.99 s but frames with a chair 12 → 9; 320 px: 0.80 s, 7 |
| `torch.compile` (default, max-autotune) | steady state 64 vs 72 ms per frame (1.11x, below the 1.3x bar); every new phrase length recompiles (36–137 s); scores drift up to 0.03. Kept behind `DETECTOR_COMPILE=false` |
| ONNX / TensorRT | export fails: `aten::isin` unsupported (TorchScript exporter, opset 17); the dynamo exporter fails decomposing the graph. Would need rewriting parts of Hugging Face's Grounding DINO; not pursued |

`scripts/bench_perception.py [--compile]` re-runs the model timings (stop the Console first); keep using it for
Guidance's live-frame budget.

## Known

- Whisper's hallucination filter in the speech service drops a lone "Thank you!" (one of Whisper's inventions on
  silence), so that phrase on its own gets no turn.
- The 0.6 s end-of-speech silence is the speech service's `SPEECH_END_SILENCE_S`; lowering it cuts people who pause.
