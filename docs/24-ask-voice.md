# Ask: talk to Basir in Arabic or English

The **Ask** tab in the Console and a **Hold to ask** button on the phone page let you ask
"where is my water bottle?" by voice or by typing, in Arabic or English. Basir answers in the
same language, in writing and out loud.

The answer comes from the keyframe memory ([26](26-memory.md)): "I saw your chair 3 minutes ago,
the picture is on your screen", with the keyframe and the object's mask shown on the phone and in
the Ask tab. When the memory is off (no database), the answer says nothing has been remembered yet.

## How it works

```
Phone page (hold to ask) ── WS /ws/ask/{device} (:18001, token first) ──┐
Console Ask tab (mic, text) ── WS /ws/ask, POST /api/ask (:18000) ───────┤
                                                                          ▼
  AskSession (basir/ask/session.py)
    speech → Whisper transcript (+ its language)            speech service :18090
    → Gemma 4 with the find_object tool                      llm (llama.cpp) :18085
        find_object(phrase, phrase_en) → MemoryLocator        keyframe memory (docs/26)
    → a "sighting" event with the signed picture link
    → answer streamed as text, each sentence spoken            speech service /tts
```

1. **Listening.** The browser captures the microphone with an AudioWorklet, resamples it to
   16 kHz 16-bit PCM and streams it over the WebSocket. The server relays it to the speech
   service's `/stt`. Silero VAD finds the end of what you said; releasing the button also sends
   `end`, which decodes straight away.
2. **Transcribing.** faster-whisper large-v3-turbo transcribes it and detects whether it was
   Arabic or English. Arabic goes to the Arabic-dialect Whisper when its model is installed.
3. **Answering.** Gemma 4 E4B gets a system prompt in the question's language. It calls
   `find_object(phrase, phrase_en)` when you ask where something is (`phrase_en` is the name in
   English, for the detector). Since smart querying it may add `attributes`, `near` and `place` (English) when
   you describe which one ("the white book", «الكرسي الخشب»); the result then carries `described`, `checked`
   (`match` / `no_match`) and `why` from the picture check ([30](30-smart-querying.md)). The tool's answer comes
   from the `MemoryLocator`, or `NoMemoryYet` when the memory is off. Thinking is off, because a spoken answer
   would wait for every hidden token.
4. **Speaking.** The answer streams to the page as text. Each finished sentence goes to the
   speech service's `/tts` while the next is still being written. Arabic sentences use the
   tiny-voca voice and English sentences use Piper, chosen per sentence by its script.
5. **Interrupting.** Pressing Stop cancels the answer at once. Talking over it also works,
   because the microphone stays open while Basir speaks:
   - `speech_start` alone only lowers the answer's volume. The phone's own speaker can trigger
     the voice detector.
   - The laptop interrupts when Whisper's transcript has words that are not in the answer:
     2 new words in a partial transcript, or a whole new question.
   - A transcript whose words are mostly the answer's (60 % or more) is the speaker's echo. It
     is ignored and logged as `echo` on the Conversations tab.
   - If the answer was already all sent but is still playing (up to 20 s later), the laptop
     sends `stop_audio` instead.

   Either way the browser drops the audio it holds, and an interrupted answer is not remembered.

### Questions that must search: the locating trigger

`asks_location` (`basir/ask/tools.py`) decides, before the LLM runs, whether a question asks to locate
something or to be led to it. For those the first round sends `tool_choice: "required"`, so Gemma must
call `find_object`, and the phone says "Let me look." at once. Gemma 4 E4B otherwise often answers
without searching: in 2026-12-07 it said "I'll look for the chair now" to half of the Arabic where-questions,
and on the 2026-12-10 walk "Can you give me directions for my lamp?" got "I do not have directions for the
lamp. I only know when it was last seen", taken from the history without a search.

What it matches:

| | English | Arabic (MSA, Egyptian, Levantine, Gulf) |
| --- | --- | --- |
| Where / seen | where (is, are, was…), have you seen, did you see, find my, look for, locate | وين، فين، أين، شفت، رأيت، لقيت، دوّر، ابحث |
| The way | directions, which way, the way to, path / route to, how do I get / go / reach, navigate | كيف / ازاي أروح، أوصل، منين، الطريق، الاتجاه، لفين |
| Lead me | take / lead / guide / bring / walk / show / point me (to) | ودّيني، خدني، خذني، دلّني، وصّلني، وجّهني |
| Find it for me | can / could you find, help me find, is there a … around here | تلاقي، لاقيلي |

Small talk ("how are you", "Can you hear me?", "is there anything else", «كيف حالك») does not match.

**Follow-ups.** The session remembers the last object it searched for. A locating question then gets one
extra line, "(If this question names no object, it means the lamp from before.)", so "how do I get there?"
or «ودّيني هناك» searches for the lamp, not for "get-to". The line is not kept in the history.

**The prompt** also says to search every time someone asks how to get to something or to be taken there,
even after an earlier search (the user may have moved), and never to say there are no directions without
calling the tool.

Measured with the live Gemma on 6 direction questions (3 English, 3 Arabic, `tests/test_ask_live.py`):

| Setup | Searched |
| --- | --- |
| Old prompt, tool call optional (before 2026-12-10) | 0 / 6 |
| New prompt, tool call optional | 3 / 6 |
| New prompt + trigger (now) | **6 / 6** |

A mis-heard question still fails: Whisper heard "Where's my lamp" as "Waste my love" once, which nothing matches.

### The language line

The prompt ends the question with "Answer in English." or "أجب باللغة العربية.". notebookllm-minus
measured that the model answered an Arabic question in English 4 times out of 4 after a few
English turns, whatever the system prompt said. The same line placed last fixed it (0 of 4).

## Running it

```bash
scripts/stack.sh up --voice     # the usual stack plus speech (add --local-llm for Gemma, docs/58)
uv run python scripts/serve.py  # the Console; then open http://127.0.0.1:18000/ask
```

On the phone, open `https://<laptop IP>:18001`. The Ask card appears once the phone is paired.
Hold the button, speak, release.

The Console shows **LLM** and **Speech** dots in its header. With the speech service down, typed
questions still work and the page says voice is off.

### GPU memory

The 8 GB GPU holds Gemma 4 E4B Q4_0 (about 4.6 GB plus its context), Whisper (about 1.2 GB, or
2.1 GB with the Arabic model) and Basir's GPU worker. That fits only if nothing else holds the
GPU. **notebookllm-minus's Ollama and speech service hold about 7 GB while they run**, so stop
them first. `stack.sh up --voice` warns when it sees them.

- `LLM_GPU_LAYERS` in `env/stack.env` (default 99, meaning all layers) moves part of the model
  to the CPU. Answers get slower but fit.
- Whisper moves itself to the CPU when the GPU has less than `SPEECH_GPU_MIN_FREE_MB` free.
  Transcripts then take a few seconds instead of half a second.

### Measured (2026-12-06, RTX 4060 8 GB)

Timed from the question's text reaching the session (Whisper's own decode, about half a second, comes before this):

| Question | First text | First audio | Last audio generated |
|---|---|---|---|
| Where is my water bottle? | 0.46 s | 0.72 s | 1.01 s |
| وين زجاجة المية؟ | 0.43 s | 0.87 s | 1.58 s |
| Where are my keys? | 0.48 s | 0.68 s | 1.01 s |
| فين مفاتيحي؟ | 0.42 s | 0.74 s | 1.51 s |

Each answer includes one `find_object` call. These timings are from before the memory existed
([26](26-memory.md#5-measured-rtx-4060-laptop-fr1_room-46-keyframes) has them with it). GPU memory then: 6.7 of 8 GB with Gemma (about 4 GB), Whisper,
the Console's worker, notebookllm-minus's speech process (1.2 GB) and the browser. Only the base
Whisper is installed; the Arabic-dialect model is not converted yet.

## Settings

| Setting (`env/.env`) | Default | Does |
|---|---|---|
| `LLM_URL` | `http://127.0.0.1:18085` | llama.cpp server |
| `LLM_MODEL` | `gemma-4-e4b` | the server's model alias |
| `LLM_MAX_TOKENS` / `LLM_TIMEOUT_S` | 400 / 60 | answer length cap and timeout |
| `SPEECH_URL` | `http://127.0.0.1:18090` | speech service |
| `ASK_LANG` | `auto` | `auto` follows each question; `ar` or `en` pins one |
| `ASK_DEFAULT_LANG` | `en` | when a question's language is unclear |
| `VOICE_AR` / `VOICE_EN` | blank | voice ids from `/voices` (blank: tiny-voca, Piper lessac) |

`env/stack.env` has `LLM_GPU_LAYERS`, `SPEECH_DEVICE`, `SPEECH_GPU_MIN_FREE_MB`,
`SPEECH_CPU_THREADS` and `SPEECH_ARABIC_WHISPER`.

## Wire protocol (both WebSockets)

Client to server:
- Binary frames: 16 kHz mono 16-bit PCM from the microphone.
- `{"type": "ask", "text"}`: a typed question.
- `{"type": "end"}`: the talk button was released.
- `{"type": "interrupt"}`: stop the answer.
- `{"type": "config", "lang", "muted"}`.

Server to client:
- `ready` (with `speech`: whether voice is available).
- From the transcript: `speech_start`, `partial`, `discarded`.
- For each turn: `user`, `tool`, `delta`, `audio` followed by binary PCM, `done`, `turn_end`.
- At any time: `interrupted`, `stop_audio` (stop playing the last answer), `echo` (heard the
  answer's own echo and ignored it), `speech_error`, `error`.
- For each turn that searches: `searching` (before the search) and `sighting` (with the picture link).
- While guiding to a found object ([29](29-guidance.md)): `guide` (bearing, distance, height, text, state, the target's
  `position`), `guide_say`, `guide_found` / `guide_track` (the mask as a `polygon` in the frame's pixels, `size`, `seq`),
  `guide_lost`, `guide_moved`, `guide_next`, `guide_done` (`why`). Events with `say` also arrive as spoken audio.

The phone socket needs the device token as its first message, exactly like `/ws/stream`. On the
Console, `OriginGuard` refuses pages from other sites.

`POST /api/ask {text, lang?}` answers a typed question as JSON
(`{"answer", "lang", "tools"}`), with no audio.

## Watching and debugging: the Conversations tab

The phone is only a microphone and a speaker. Whisper, Gemma and the voices all run on the
laptop, behind the Console. **Observe → Conversations** (`/conversations`) shows every
conversation live, from phones, the Ask tab and `POST /api/ask`:

- **Conversations list:** client (device id, `console` or `api`), connected or closed, voice on
  or off, number of turns, last question.
- **Each turn:**
  - The question, its language and source (voice or typed), and **what the microphone sent**,
    as a WAV you can play. Use it to see whether a wrong transcript was Whisper's fault or the
    microphone's.
  - **Timings:** speech to text (button released to transcript), first token, first audio, total.
  - Each `find_object` call: the raw arguments Gemma wrote and the full result.
  - The **exact messages sent to Gemma** in each round, including the system prompt, history,
    language line and tool results, and which tools were offered.
  - The answer as it is written, then each spoken sentence with its voice, the time to its first
    audio and its audio as a WAV.
  - The status (done, interrupted or error) and the error.
- **Connection log:** speech start, discarded utterances, released, interrupted, closed.
- **Services:**
  - llama.cpp: model, context per slot, busy slots.
  - Speech service: Whisper model and device, voices loaded.
- **Server log:** the Ask code's log lines (`basir.ask`, `basir.api.ask`).

It is in memory only: the last 50 conversations, 30 turns each, and audio on the newest 20 turns.
Restarting the Console clears it. The same data is in JSON at `GET /api/ask/conversations` and
`GET /api/ask/conversations/{id}`, and live on `WS /ws/ask/monitor`. All of these are on the
Console only (loopback, Origin-checked), never on the phone listener.

## Metrics and traces

The Prometheus metrics:
- `basir_ask_questions_total{lang,mode}`
- `basir_ask_tool_calls_total{tool,status}`
- `basir_ask_first_token_seconds` and `basir_ask_first_audio_seconds`, timed from the end of
  the question

Prometheus also scrapes llama.cpp's own `/metrics` (job `llm`). With Langfuse configured
([06](06-experiment-tracking.md#langfuse-tracing-and-prompt-versions)), each turn is a trace (`ask.turn`) and each LLM
round inside it a generation (`ask.llm.0`, `ask.llm.1`, …) with the exact messages, the tool calls and the
`tool_choice`, linked to the version of the system prompt that answered. The Conversations tab names that
version too (`prompt` on each LLM request: `ask-system-en v3`, or `(code)` when Langfuse is off).

## What came from notebookllm-minus

- `speech/`: the speech service, copied from notebookllm-minus at commit `cf7bc38`
  (see `speech/README.md`). Basir adds a GPU image.
- `basir/ask/sentences.py`, `language.py` and the session's turn and barge-in logic: ported from
  `VoiceSession`, `sentences.py` and `answer_language.py`.
- `basir/api/static/ask/`: the AudioWorklet and the PCM helpers, from `voice_worklet.js` and
  `voice_core.js`.

The LLM differs. notebookllm-minus runs Gemma 4 on Ollama on the host. Basir runs it in a
llama.cpp container in its own stack (`ggml-org/gemma-4-E4B-it-GGUF`, Q4_0, image
`server-cuda12-b11749`).

## Tests

- `tests/test_ask.py`: language, sentences, the tool, the LLM client against a fake server
  (streamed text and a streamed tool call), the session's turn, barge-in, history and failures.
- `tests/test_ask_monitor.py`: what a turn records (tool arguments and results, LLM rounds,
  sentences, audio, timings), errors and interruptions, audio trimming, the monitor routes and
  socket, and that none of it is on the phone listener.
- `tests/test_ask_api.py`: the tab, `/api/ask` in both languages, both sockets, the token and
  Origin checks.
- `tests/test_ask_live.py` (`-m network`): Gemma calls the tool and answers in the question's
  language; a TTS-to-STT round trip per language. Each test skips when its service is not
  running.
- `speech/tests`: the speech service's own tests (`cd speech && uv run pytest`).

## Which LLM answers: local Gemma or Claude (2026-12-10)

`LLM_PROVIDER` in `env/.env` picks it; `basir.ask.make_llm` builds the client and `AskSession` does not know which:

- `local` (default): llama.cpp with Gemma 4 E4B on the GPU (`LLMClient`).
- `anthropic`: Claude through the Anthropic API (`basir/ask/claude.py`, `ClaudeClient`), model `ANTHROPIC_MODEL`
  (default `claude-haiku-5-5`, docs/46), key `ANTHROPIC_API_KEY`. A call gives up after `ANTHROPIC_TIMEOUT_S`
  (15 s) and is retried `ANTHROPIC_MAX_RETRIES` times (1). Since docs/58 the picture check and guidance's
  same-object check also run on Claude, and the local Gemma is off unless `LLM_FALLBACK_LOCAL=true`.
  See "What goes to the cloud" below for what leaves the laptop.
  - No thinking before answering (`between_tools`, effort low), no temperature (the model refuses one).
  - The locating trigger's forced search becomes `tool_choice: auto` plus a system line naming `find_object`
    (Sonnet 5.5 refuses forced tool use).
  - The turn that called a tool goes back as Claude's own content blocks (its thinking blocks must be returned
    unchanged).
  - The system prompt and tool list are cached (reads cost a twentieth of fresh input).
  - A refused question is re-run on another model by the API's server-side fallback.

### What goes to the cloud (with `anthropic`)

Each answer sends Anthropic:
- the transcribed question and the earlier turns of the conversation;
- the system prompts, which hold the owner's name once Basir knows it and the names, relations and notes of the
  people introduced in the session (docs/41, docs/45);
- the tool results: object names, how long ago each was seen, directions in words, and the people tools' answers
  (names, who is in view).

Since docs/58 it also sends **object pictures**: the picture check's numbered crops of the top candidates for a
question, and, while guiding, the stored picture of the object next to one live box when their looks are unsure.
These are crops around detected objects, not whole frames, but a crop can show whatever is next to the object.
It never sends faces or face embeddings, audio, positions or maps: speech-to-text, text-to-speech, the face models
and the detection, segmentation and embedding models run on the laptop. How long Anthropic keeps API requests is set by its data
retention policy for the API (https://privacy.anthropic.com). With `local`, nothing leaves the laptop.

Why: moving Ask off the GPU frees about 3.3 GB for the vision models of the accuracy plan. A smaller local Gemma
(4 E2B) was tried first with `scripts/eval_ask_llm.py`, 25 answers against a scripted room. It said the wrong
side for 3 of 14 found objects and saved only 0.8 GB, so it was dropped. Switch to `anthropic` only after the same
script passes with `--provider anthropic` (tool, object, language and side all 100 %, like E4B).
