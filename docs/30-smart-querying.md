# 30 Smart querying: "the white book, not the blue one"

Up to guidance, "where is the book?" found *a* book. Each keyframe kept only its single best detection, and the colour,
the thing next to it and the room were dropped.

Smart querying understands which one you mean:

- **Attributes:** "the white book", «الكرسي الخشب» (the wooden chair), "the thick book".
- **Relations:** "the chair with the teddy bear on it", "the book next to the lamp".
- **Place:** "the keys in the kitchen" (a soft preference, not a filter).

Plain questions ("where is the laptop?") take exactly the spatial memory path, with the same latency.

## How it runs

1. **The question.** Gemma's `find_object` call gains three optional English fields: `attributes` (a list), `near` and
   `place` ([24](24-ask-voice.md)).
   - Gemma often leaves the description inside the name (`phrase_en: "wooden chair"`), so `run_tool` moves known
     describing words and "next to / near / on …" out of the English name (`split_name` in `basir/ask/tools.py`).
   - If the English name is bare, it also reads them from the user's own words, when those are English.
2. **Candidates.** With a description, every distinct box of a keyframe is a candidate (up to 4, IoU ≤ 0.5), so the
   white book can win even when the blue one beside it scores higher. The keyframe search also adds frames close to
   the described text ("white book"), without pushing out frames that match only the noun.
3. **Scores** (`basir/memory/describe.py`), added to the spatial memory score for the best 12 candidates:

   | Part | How | Weight |
   |---|---|---|
   | attribute | SigLIP 2 similarity of the crop (15 % margin) to "a photo of a white book" minus its similarity to "a photo of a book", spread to 0–1 over the candidates | 0.5 |
   | near | Grounding DINO looks for the other object on the same keyframes (cached). The score is exp(−distance / 1.5 box diagonals) to its nearest box; 0 when it is not in the frame | 0.3 |
   | place | SigLIP 2 similarity of the whole keyframe to "a photo of a kitchen" (one pgvector query), spread to 0–1 | 0.2 |

4. **The picture check** (`basir/query/rerank.py`; on Claude since docs/58, `ClaudeReranker`). This runs **only when the best two distinct candidates score
   within 0.2** (`QUERY_RERANK_MARGIN`), that is, when the scores alone cannot tell them apart.
   - The local Gemma 4 E4B gets the 4 best distinct crops side by side in one numbered image and answers with JSON:
     `{"pick": n | null, "why": "..."}`.
   - Its pick goes first.
   - `null` means none of them looks like the description, and the answer says so: "I saw a book, but not a red one;
     the closest is on your screen". Guidance does not start in that case.
   - A timeout (1.5 s) or a bad answer keeps the scored order.
5. **The answer.** The tool result carries `described`, `checked` (`match` or `no_match`) and `why`, and the prompt
   asks Gemma to say which one it found.

The picture check never leaves the laptop, even when Claude answers Ask (docs/24):
- it uses the Gemma already serving Ask, with its vision projector (`mmproj`) loaded on the **CPU**
  (`Docker/llm/compose.yml`, `LLM_MMPROJ_OFFLOAD`);
- the projector is 0.56 GB, and the GPU had about 0.2 GB to spare;
- the Console sends one tiny check at start-up, so the first real one is not cold.

## Budget (step 0, before building)

`scripts/bench_rerank.py`: the hand-placed boxes of `eval/phase4/masks.yaml`, with the target among other objects.
"Which one shows the {phrase}?"

| Layout | Right | Time p50 |
|---|---|---|
| 5 separate 224 px images | 60 % | 4.5 s |
| 5 crops in one 224 px montage | 90 % | 1.6 s |
| 5 crops in one 160 px montage | 95 % | 1.07 s |
| **4 crops in one 160 px montage** (used) | 90–100 % | 0.42–1.09 s |

- Separate images are slower because each one is encoded by the CPU projector on its own, and they come out worse.
- Gemma 4's template needs `enable_thinking: false`. Otherwise the 48-token answer is spent thinking and comes back
  empty.
- GPU memory: unchanged (the projector runs on the CPU; 6.7 GB in use with the stack and Console).

## Evaluation

`scripts/eval_query.py <set>` (MLflow `phase5-querying`):
- **Memory.** It replays the set's sequences into the throwaway database.
- **Passes.** It asks every query in four passes:
  - `baseline`: the spatial memory locator, noun only;
  - `hybrid`: the expected description, scores only;
  - `full`: with the picture check;
  - `e2e`: Gemma parses the question itself, as in Ask.
- **Scoring.** A query is right when the winning box overlaps (IoU ≥ 0.5) a labelled box of the target instance on
  that keyframe's dataset frame.
- **Labels.** `--label` writes every detected box of each noun on contact sheets, and the set's `instances` list the
  boxes of each object, checked by eye.

### TUM smoke set (development, not the gate)

[`eval/phase5/tum_queries.yaml`](../eval/phase5/tum_queries.yaml), 14 queries over fr1_room and fr1_desk:
- the white "OpenCV" book, a thick dark-blue book and a light-blue book;
- wooden chairs and dark office chairs, one with the teddy bear on it;
- 4 of the queries in Arabic.

| | Baseline | Scores | Scores + picture check | End to end |
|---|---|---|---|---|
| First run | 57 % | 93 % | 86 % | 71 % (parsed right 29 %) |
| Check only within the 0.2 margin, parse fallback | 57 % | 93 % | **93 %** | **93 %** (parsed right 86 %) |

- Locate time, described questions: 0.13 s with scores only; 0.47 s p50 with the check (it runs on about 60 % of
  them, 1.1–1.4 s each).
- Plain questions are unchanged (Spatial memory `eval_spatial.py` reproduces: median 11 cm, bearings 100 %).

What the runs showed:

- **The picture check is worse than the scores when the scores are sure.** On the first run it overturned two right
  answers ("the book with the purple cover", gap 0.50; "the book next to the white book", gap 0.24) and fixed only the
  tie ("the thick book", gap 0.00). Hence the margin.
- **Gemma rarely fills `attributes` itself.** It writes `phrase_en: "wooden chair"`, or `"dark blue"` as one
  attribute. The deterministic fallback fixed most of the end-to-end loss.
- 14 queries on two kinds of object are too few to tune weights on. The weights above were set once and not tuned.

### The gate: a staged realme set (to record)

PLAN's done-when: attribute queries right on a 30-query set at ≥ 80 %. That needs real look-alikes, which TUM barely
has.

**Recording guide:**

1. Stage 8–10 pairs that differ in one way, at least 0.5 m apart, in normal light. For example:
   - two mugs of different colours;
   - a black and a white charger;
   - a red and a blue book;
   - a big and a small bottle;
   - glasses on the desk and glasses on the bed;
   - a remote next to the TV and a remote next to a laptop;
   - keys in a bowl and keys on a shelf;
   - a wooden spoon and a metal one.
2. On the phone page, start the stream (AR mode if it works, colour only is fine) and press **Record**.
3. Walk slowly for 2–3 minutes. Show each object for a second or two, from two angles, and both objects of a pair in
   one view at least once.
4. Optionally record a second, shorter session later the same day (for "this morning" questions).

**Then:**
1. Copy `eval/phase5/tum_queries.yaml` to `eval/phase5/queries.yaml`.
2. Set `sequences` to the new `datasets/phone_*` folders and `nouns` to the objects.
3. Run `scripts/eval_query.py eval/phase5/queries.yaml --label`.
4. Fill in `instances` from the sheets.
5. Write 30 queries: 14 attribute, 6 relation, 4 place, 2 time, 4 Arabic.
6. Run without `--label`.

## Known

- The picture check costs 1.1–1.4 s when it runs, because the projector runs on the CPU. It runs only on close calls.
- Relations are 2D (box distance in the keyframe). "On" and "next to" score the same, and an object with nothing of
  the other kind in its frame gets no bonus.
- Place is a soft preference from one SigLIP similarity. Keyframe captions were not needed on TUM, so they were not
  built.
- `checked = no_match` relies on Gemma saying null. On TUM it once said none for the right chair; the scored order was
  kept and the answer was still right.
- Settings: [01](01-setup.md) (`QUERY_RERANK*`).
