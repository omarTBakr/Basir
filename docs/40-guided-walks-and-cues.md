# 40. Guided test walks, and directions you can hear and feel

2026-12-12. Two changes to the phone page, both for the colour-only phone in use (a realme C75: no ARCore).

## Directions you hear and feel

Guidance (docs/39) used to buzz once every 1.5 s when the angle was more than 15° off. Someone who can't see the
screen couldn't tell which way to turn from that. The exact-heading angle (+ = right) now also drives a sound beacon
and vibration patterns (`basir/api/phone/cues.js`):

| angle | sound | vibration |
| --- | --- | --- |
| within ±10° (on track) | quick high double tick (1320 Hz) | a light tick every 3 s |
| right (10–135°) | a pulse, panned right in headphones | two short `[40, 60, 40]` |
| left (−10 to −135°) | a pulse, panned left in headphones | one long `[160]` |
| behind (beyond ±135°) | a low pulse | three long |
| found | a rising chime | the long "found" buzz |

- **Pitch:** the phone speaker is mono, so the angle is also in the pitch. Just off ahead it is 880 Hz; behind it
  is 330 Hz.
- **Pulse rate:** pulses come faster as the object gets closer (every 350–1400 ms, from the distance).
- **Vibration rate:** buzzes repeat more often the further off you are (every 1–3 s).
- **Quiet while Ask is busy:** the beacon is silent while Ask hears you, thinks or speaks. The microphone never
  takes a beep for words, and answers are never covered.
- **Smoothness:** `ask.js` calls `cues.update(angle, distance)` on every animation frame. The angle already includes
  the phone's own turn since the last laptop answer, so the sound follows the phone at once.

**Settings → Directions you hear and feel:**
- **Guidance sound:** on or off.
- **Guidance vibration:** on or off.
- **Try the cues:** goes round every direction (ahead, 45°, 90°, 135° right, behind, then left) for about 2 s each,
  so the sounds and buzzes can be learnt before a walk.

Browsers start audio only after a tap. Start, the bubble, Try the cues and the walk's Start all unlock it.

## Guided test walks

Most of the remaining checks wait on a real walk. A free-form recording doesn't say what you meant to test: which object,
when you asked, where you turned. A guided walk does.

**Scripts:** `eval/walks/<name>.yaml` (`basir/ingest/walks.py` checks them):
- Each step is one of `calibrate`, `pan`, `walk`, `turn`, `ask` or `follow`.
- It has text in English and Arabic.
- `ask` and `follow` steps name the object and the question to ask.
- `pan`, `walk` and `turn` steps can move on by themselves after `min_s`.

The default `room_walk.yaml` goes:
1. Check calibration.
2. Turn slowly all the way round.
3. Walk across the room.
4. Ask for three objects.
5. Turn around quickly, which forces a tracking drop.
6. Ask again.
7. Ask and follow guidance to one object until it is found.

**Edit its objects to match your room before recording.**

**On the phone:** Start the camera → Settings → Guided test walk → Start.
- The phone asks for the scripts over its authenticated stream socket (`{"type": "walks"}`).
- It starts a recording named after the walk (`{"type": "record", "on": true, "walk": name}`). A plain recording
  that is already running is stopped first.
- A card over the camera shows each step. The phone speaks it (browser speech synthesis) and buzzes.
  - **The microphone pauses while a step is spoken**, so a step is never taken for a question.
- Moving on:
  - Tap the card, or Next.
  - `pan`, `walk` and `turn` steps move on by themselves after `min_s`.
  - A `follow` step moves on 2.5 s after Basir says the object is found.
- Stop ends the walk and the recording.

**What the recording gets** (beside the TUM files, `basir/ingest/recorder.py`):
- `marks.jsonl`: one line per step the phone moved to: `step`, `kind`, `walk`, `index`, `object`, `question`, the
  phone's `timestamp` and the server's `t_wall`. There is also a `start` and an `end` line.
- `questions.jsonl`: every Ask question from this phone while recording. Each line has the transcript, language,
  status, answer and timings, plus each `find_object` call with its arguments and result. The result keeps the best
  sighting's directions, position, rough flag and session, but not its picture.
  - Written from the Ask monitor's finished turn (`Conversation.on_turn_finished`), so a plain recording gets it too.
- `session.json`: `walk`. Resuming after a reconnect keeps it.

**Scoring:**

    uv run python scripts/score_walk.py --latest <device> [--mlflow]
    uv run python scripts/score_walk.py datasets/phone_<device>_<stamp> [--walk room_walk]

Each step's window runs from its mark to the next. Questions and guidance events fall into the step whose window
holds their wall-clock time (`basir/guidance/walk_score.py`).
- **`ask` step:** was a question asked, was the step's object looked for and found, how long the answer took, and
  was it rough.
- **`follow` step:** the guidance events through `score_events` (docs/38): found or not, and seconds to found.
- **Overall:**
  - Ask steps found.
  - Follow steps found.
  - The exact-heading gate (median ≤ 5°, 95 % ≤ 15°, docs/39) over every camera check.

It writes three files to `reports/walks/<recording>/`:
- `report.md`
- `scored.json`
- `labels.yaml`: what each ask step found, with `correct: null` for you to confirm by eye.

`--mlflow` logs to the experiment `walks`. It needs no database and no GPU.

## Limits
- The walk speaks with the phone's own voices. If the phone has no Arabic voice, Arabic steps are shown but not
  spoken.
- Stereo panning needs headphones. On the speaker, only pitch and rhythm carry the side.
- Web vibration has no strength control: only the pattern and timing carry meaning.
