# 31 The live pipeline under load (Phase 6)

PLAN's Phase 6 budget:
- query → answer under 2 s;
- at least 2 keyframes/s;
- with phones streaming and guidance running at the same time.

This page is the measurement, what was changed, and the native-app decision.

## The harness

`scripts/load_live.py` runs against the running Console.

1. It streams N simulated phones (TUM fr1_room / fr1_desk at 15 fps, with depth and pose, like ARCore).
2. Meanwhile it asks a question every 4 s through `POST /api/ask`, from a fixed mix:
   - plain where-questions;
   - two described ones (the Phase 5 picture check);
   - small talk.
3. A found answer starts Phase 4 guidance on the phone that moved last. With several phones, several are guided at
   once.
4. It diffs Prometheus before and after each run and reports:
   - answer time p50/p95 per kind;
   - keyframes stored per second;
   - frames dropped;
   - detection cache hit rate;
   - GPU memory;
   - per caller of the GPU worker: requests, mean wait, mean run (the new `basir_worker_wait_seconds` and
     `basir_worker_run_seconds {caller, kind}`).
5. Results go to `reports/load_live/results_<label>.json` and MLflow `phase6-live`.

## What it found, and the changes

All work on the GPU goes through one pipe to the worker process: live batches, keyframe embeddings, guidance checks,
and question-time detection, segmentation and embeddings. It was served first come, first served, behind one lock.

| Change | Why |
|---|---|
| **Priority lock** (`basir/core/priority.py`, used by `ProcessBackend`) | Waiting requests are served in this order: **question** (locate, sighting picture), **guidance**, **live batches**, **keyframes**. A request that has waited 1 s goes first, so nothing starves. Callers mark themselves with `WORKER_CALLER`, a context variable that `asyncio.to_thread` carries into the thread talking to the worker. With first come, first served, a question's GPU request waited 54 ms on average at 3 phones (about 10 requests per question). |
| Live batches above keyframes | The first order put live batches last. Dropped live frames at 3 phones rose from 5 % to 27 %, and the phone page lowers its frame rate when its frames go unanswered. A live batch is ~3 ms; keyframes have their own queue and lose nothing by waiting. |
| **Shared guidance budget** (`GUIDANCE_TOTAL_CHECK_HZ` = 4) | A guidance check is ~110 ms of GPU. Four guided phones at 2 Hz kept the GPU about 60 % busy on guidance alone, and plain answers at 4 phones went to 2.27 s p50. Past 4 checks/s in total, each guided phone's check rate drops (2 phones: 2 Hz each; 4 phones: 1 Hz each). |
| No WebSocket compression (`ws_per_message_deflate=False`, `scripts/serve.py`) | py-spy on the Console under load showed ~7 % of its samples compressing WebSocket messages, mostly the Live tab's JPEG frames, which do not compress. |
| Picture check warm at start | The first picture check after a start timed out (1.5 s); one tiny check at start-up fixed it (Phase 5). |

## Results

Plain where-questions, answer time p50 / p95 (the whole answer: Whisper is not in this path, the LLM is). 65 s per run,
a question every 4 s.

| Phones | Before (first come, first served) | After | Keyframes/s | Dropped live frames (before → after) | Question wait per GPU request (before → after) |
|---|---|---|---|---|---|
| 1 | 1.88 / 2.44 s | 1.39 / 2.18 s | 0.62 | 5 % → 2 % | 2 → 4 ms |
| 2 | 1.77 / 2.70 s | **1.49 / 1.88 s** | 1.03 | 5 % → 3 % | 22 → 2 ms |
| 3 | 1.68 / 2.76 s | 1.27 / 2.07 s | 1.65 | 5 % → 9 % | 54 → 18 ms |
| 4 | 2.27 / 2.80 s (with the priority lock, before the guidance budget) | **1.56 / 2.22 s** | **2.00** | 27 % → 13 % | 46 → 11 ms |

- Described questions (with the picture check when it runs): 1.5–2.6 s p50, 1.6–3.2 s p95.
- GPU memory: 6.66 GB throughout (no change; the picture check's projector is on the CPU).
- Detection cache: 95–99 % hits during the runs.
- Each phone offers ~0.6 keyframes/s. That rate comes from the keyframe gate (motion, blur, novelty), not from the
  GPU: a keyframe embedding batch runs in ~10 ms. 2 keyframes/s takes 4 phones, and is reached there within the
  answer budget.
- The run-to-run spread with 9 plain questions per run is ±0.2 s on the p50. The order of improvement is consistent;
  the second decimal is not.

**Budget met:** answers under 2 s p50 (≤ 2.3 s p95), 2 keyframes/s at 4 phones, guidance running, VRAM unchanged.

## Profile

- **py-spy** (`uvx py-spy record -p <Console pid> -f raw`, 30 s at 2 phones): the event loop is mostly idle.
  - The visible costs were WebSocket compression (removed) and voxel fusion for the 3D map (~8 %, in a thread).
  - No Python hot spot sits on a question's path.
- **GPU:** the per-caller run metrics replace a `torch.profiler` pass.
  - question requests 25–55 ms each;
  - guidance checks ~110 ms (detect + segment);
  - keyframe batches ~10 ms;
  - live batches ~3 ms.
  - The models already run in bf16 with warm kernels ([28](28-latency.md)).
  - Guidance is the largest GPU user, which is why it got a budget.

## Native app: not now

The PLAN asks for a native app only if WebXR's frame rate or foreground-only streaming blocks guidance.

- The recorded realme sessions (colour mode, `datasets/phone_*`) arrive at ~8 fps (332 frames in 41 s).
- Guidance checks at 2 Hz and needs one posed frame per check. The phone projects the target ring itself every
  animation frame, so the stream rate does not limit how smooth it looks.
- The server keeps up with 4 phones at 15 fps.

Neither condition holds, so the phone stays a web page. Reasons that would reopen this:
- AR mode on the realme cannot deliver pose and depth (the user's test, pending);
- streaming must continue with the screen off.

## Known

- The load test uses simulated phones on the laptop itself, so Wi-Fi is not in it. The live demo on the realme
  (PLAN's done-when) is the user's test.
- `POST /api/ask` guidance has no socket and runs until its timeout, so the harness keeps more phones guided than a
  real household would. That makes it a harsher test than real use.
- Dropped live frames rise with phones (13 % at 4). Those are the stub model's per-frame answers. Keyframes,
  guidance and the map take frames at receipt, before that queue.

Re-run: `python scripts/load_live.py --phones 1,2,3,4 --label <name>` with the Console running.
