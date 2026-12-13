# 35 Independent phone sessions

Every phone session stands alone: two phones never mix, and neither do two sessions of the same phone. A *session*
is one streaming connection, `phone_<device>_<start time>`.

| What | Separate sessions (`SEPARATE_SESSIONS=true`, the default) | Shared (`false`) |
|---|---|---|
| Coordinates | Each session is its own world; a lost-tracking restart continues in it (chained segments, [32](32-colour-only.md)); with `ESTIMATE_CHAIN_SEGMENTS=false` it is a segment world `<session>.s<n>` | Colour-only sessions relocalise into `HOME_WORLD` ([32](32-colour-only.md)) |
| Live map (3D map tab, Guide me floor path) | Starts again when the phone's frames come from a new session (or a new segment, with chaining off) (viewers get `{"type": "reset"}`; markers cleared) | The same |
| A phone's question (`find_object`) | Only that session's keyframes, its segments included: the one streaming now, else the phone's latest | Every phone's and session's keyframes |
| A Console question (no phone) | Every session (the operator's view) | Every session |
| Objects tab | Objects per world, so per session; the world filter picks one | Per world (home shared) |
| Guide me | Only objects in the phone's current world | The same |

## How it works

- **Scope:** `MemoryLocator.scope(device)` (`basir/memory/locator.py`).
  - The asking phone's current pose names its memory session; `session_root` strips `.s<n>` / `.h` from it.
  - If the phone isn't streaming, `MemoryStore.latest_session(device)` gives its latest session instead.
  - A phone that has never streamed searches nothing: "Nothing has been remembered in this session yet".
  - The Console asks without a device, so its questions search every session.
- **Store:** `MemoryStore.nearest(..., session=root)` keeps `session = root` or `session` starting with `root.`. This is
  an exact prefix test, so `phone_a_10` is not part of `phone_a_1`, and device ids with dots still work.
- **Live map:** `MapManager.submit(frame, world)` remembers the map's world. A frame from another world clears the map
  under the map's lock before it is fused.
- **Relocalisation:** the `Relocaliser` is not created while `SEPARATE_SESSIONS` is on.
- **Evaluations:** `scripts/eval_*.py` build their own `MemoryLocator` with the default `separate_sessions=False`, so
  the TUM evaluations (several sequences in one world) are unchanged.

Other sessions' keyframes stay in the database (the Console's Memory tab lists them, and they can be deleted per
session). They are never searched from a phone.

**2026-12-13 ([41](41-people-and-session-lifetime.md)):**
- **A session outlives a short drop.** A reconnect within `SESSION_END_GRACE_S` (2 min) continues the same session,
  as a part `<session>.c<n>` (`session_root` strips it), with its own world, like an AR restart.
- **What its end erases.** When a session ends (gone longer, or End session on the phone), its people and objects
  are erased. Its keyframes stay, with faces blurred.
