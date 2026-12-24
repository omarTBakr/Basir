# 51. Every turn kept for review

2026-12-14. On the realme session of 21:42–21:51 Basir made four kinds of mistakes:
- it outlined the wrong thing;
- it said "I haven't checked where X is";
- it gave the wrong place or direction;
- it ignored an object the user had just taught it.

None of these could be checked afterwards. The session end had erased the questions and answers in the Console and
deleted the Langfuse traces ([48](48-session-privacy-and-restart.md)). The server log only showed which tools ran,
and that 7 of the 23 turns ran none.

The user chose to keep a local log of every session until they delete it (`REVIEW_LOG`, on by default).

## What is kept

`ReviewLog` ([review.py](../basir/ask/review.py)) appends one JSON line per turn to
`<data_dir>/review/<session>/turns.jsonl`. `<session>` is the phone session's name (`SessionLifetime.base`), or the
client and the date for the Ask tab and the API. Each line holds:
- the time, device, question, language, and whether it was spoken or typed;
- the prompt versions used (`ask-system@v2`, …);
- every tool call with its arguments, its status and message, and the places it found (keyframe, box, scores,
  directions);
- the spoken answer, or the error;
- which model answered each round (`llm_done`: Claude, or the local fallback) and how long the turn took.

**The picture.** The picture the phone was shown for a find (the keyframe with the object's mask) is saved next to the
line as `<turn>_<n>.jpg`. It comes from the same cache as the phone's signed picture (`SightingLinks.image`), so it is
exactly what the user saw. Faces are blurred with the GPU worker's face model before it is written. Without the face
model, no picture is kept at all.

**How it is wired.** The log takes the same trace events as the Console monitor. `AskServices.session` hands each
session both (`fan_out`). A failure in the log is logged and never reaches the conversation.

## What is erased and what is not

The session end still erases the session's people and objects ([41](41-people-and-session-lifetime.md)), the Console
monitor's copy and the Langfuse traces ([48](48-session-privacy-and-restart.md)). `review/` is not erased: it stays on
the laptop, git-ignored, until it is deleted.

## Reviewing and deleting

The Conversations tab has a "Kept for review" section:
- the sessions, newest first, with how many turns had no search or failed;
- each turn's question, tool results, answer and picture;
- **Delete this session** and **Delete all**.

The routes are on the Console only, on loopback:
- `GET /api/review`
- `GET /api/review/{session}`
- `GET /review/{session}/{name}.jpg`
- `POST /api/review/{session}/delete`
- `POST /api/review/delete-all`

`REVIEW_LOG=false` turns the log off; what was kept stays until deleted.
