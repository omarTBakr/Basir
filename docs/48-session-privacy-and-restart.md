# 48. What is left after a session; sessions that survive a restart

2026-12-14. When a phone session ended, Basir erased its people and objects ([41](41-people-and-session-lifetime.md)),
but three copies of the session stayed:
- the Console's monitor still held its questions, answers and audio;
- Langfuse kept every turn's trace;
- recordings kept every face sharp.

A Console restart had the opposite problem: it erased sessions whose phone was about to come back.

## Erased with the session

When a session ends (End session, or the phone gone longer than `SESSION_END_GRACE_S`), `session_ended` in
[app.py](../basir/api/app.py) now also does the following:
- **Forgets the Console monitor's copy.** `AskMonitor.forget(device)` drops the phone's closed conversations: their
  questions, answers, recorded audio and logs. An open one (End session while connected) stays open, but empty.
- **Deletes its Langfuse traces.** Each turn records its trace id (`langfuse_trace`). The ids are kept by phone and
  deleted with `delete_traces` (Langfuse's `trace.delete_multiple`). This is best effort: if Langfuse is down, it is
  logged and nothing breaks.

The Ask server log on the Console's Conversations tab is not filtered. It holds code log lines, not conversations.

Since [51](51-review-log.md), every turn is also kept on the laptop in `review/` (`REVIEW_LOG`, the user's choice), and
the session end does not erase it. It is deleted from the Conversations tab.

## Faces blurred in recordings

Keyframes already had their faces blurred ([41](41-people-and-session-lifetime.md)); recordings did not. When a
recording stops or pauses, `blur_recording` ([recording_blur.py](../basir/people/recording_blur.py)) passes each
picture not done yet through the GPU worker's face model, and blurs the faces in place.
- `faces_blurred.txt` in the recording lists what is done, so a recording resumed after a reconnect only has its new
  pictures checked.
- It runs in the background after the stop, because blurring every frame while recording would compete with the live
  stream for the GPU.
- `BLUR_FACES_IN_RECORDINGS` (on by default) turns it off.
- A recording stopped by a server shutdown is blurred at its next stop, if it is resumed. An older recording is not
  blurred by this change.

## Sessions kept through a restart

Before, every open session was ended at start (`sweep`). Now `SessionLifetime` keeps track of when each session's
phone was last connected:
- It records this in a new table, `live_sessions` (root, device, part, last seen).
- It updates the table every 30 s (`heartbeat`) and at shutdown, so a crash keeps sessions too.

At start, `sweep` keeps any open session whose phone was here within `SESSION_RESTART_GRACE_S` (600 s):
- `restore` puts its root back and starts the usual grace timer.
- The phone keeps retrying for 3 minutes, so it reconnects and continues the same session as its next part
  (`<root>.c<n>`, a new world, like any reconnect).
- Its people, taught objects and sightings are all still there.
- If the phone does not come back within `SESSION_END_GRACE_S`, the session ends as usual. An older open session is
  ended at start, as before.

## Tests

- `test_session_privacy.py`:
  - The monitor forgets one phone's conversations, keeps an open one empty, and returns its trace ids.
  - Trace deletion is best effort.
  - A stopped recording's faces are blurred once, and a resumed recording only has its new pictures checked.
- `test_people.py`:
  - A restart keeps a recent session and erases an old one.
  - The returning phone continues the same session as its next part.
  - A kept session ends if its phone does not come back.
- `test_memory_store.py`: `live_sessions` on Postgres.
