# 45. Basir knows who you are; every prompt versioned

2026-12-14. Asking Basir "who am I?" got "I don't know", even though it had learnt the owner's face
([42](42-front-camera-and-unsure-objects.md)). Now it asks the owner's name once and keeps it. Every prompt Basir sends
to an LLM is versioned in Langfuse. This page also explains why the local llama server is still running after the chat
moved to Claude.

## Why "who am I?" was not answered

The owner's face was kept, but only the face: the `owners` table held the device, the face views and a thumbnail. It
had no name, and nothing in the chat said who was holding the phone. The owner's face was deliberately left out of
`who_is_here` and the people prompt, so that Basir never announces or asks about its own user. The model had nothing to
answer from.

## The owner's name

- **Kept with the face.** `owners` has two new columns: `name` and `name_asked`. `MemoryStore.owner`, `set_owner_name`
  and `owner_name_asked` read and write them. The name lasts across sessions, like the face. Learning the face again
  keeps the name, and forgetting the owner on the Console forgets both.
- **Asked once.** Right after the face is learnt, Basir says "Done. I will know it is you. What should I call you?".
  An owner whose face was learnt before this change gets asked the first time Basir sees them on the front camera.
  The question waits while Basir is speaking, guiding or asking something else. If the owner does not answer, Basir
  asks again at most once a day (`NAME_ASK_EVERY_S`). An unanswered question lapses after a minute.
- **The answer.** While the question is open, the next question gets the `hint-name-pending` hint, and the people tools
  are required. A bare "Omar" therefore becomes `remember_my_name(name="Omar")`. "My name is …", "call me …",
  "اسمي …" and "ناديني …" (`names_self`) work at any time and get the same hint: without it Haiku first ran
  `find_object`. "Who am I?" / «أنا مين؟» (`asks_self`) forces no tool: the prompt has the answer.
- **Live check** (Haiku 5.5, the real store, the prompts served from Langfuse, a throwaway device): "who am I?" →
  "I know your face, but I don't know your name yet. What should I call you?"; "call me Sam" → `remember_my_name`;
  "who am I?" → "You're Sam, the owner of this phone"; «أنا مين؟» → «أنت Sam، صاحب الهاتف»; «اسمي سامي» → saved.
- **The chat knows.** A phone session's system prompt gains a part about who is using the phone:
  - `ask-owner-known` ("The person using this phone is Omar, its owner …"), so "who am I?" is answered with the name;
  - `ask-owner-unknown` (Basir knows the face but not the name: it says so and asks).
- **Seen and shown.**
  - After a flip to the front camera Basir says "I can see you, Omar." once.
  - `who_is_here` includes "the user, Omar" when the owner is in view.
  - The phone's People sheet says "Basir knows your face and calls you Omar."
  - The Console's Phone owners card shows the name.

## Every prompt versioned

Before this change only the Ask system prompt (`ask-system-en` / `ask-system-ar`) was in Langfuse. The people and
teach parts, the hints and the picture-check question were code only. Now every prompt is in one registry,
`basir/prompts.py` (`PROMPTS`), with one Langfuse text prompt per language, named `<name>-<lang>`. The table is in
[06](06-experiment-tracking.md#versioned-prompts).

- **Serving.** `served(name, lang)` gives the `production` version, cached for 60 s. When Langfuse is off or down, the
  code's text is used. The Ask session fetches all its parts in a worker thread, and the picture check fetches its
  question the same way.
- **Placeholders.** `{name}`, `{n}` and `{description}` are filled after serving by `fill()`. If a version edited in
  the Langfuse UI breaks a placeholder, the code's text is used instead of failing the turn.
- **Tracing.** Each `llm_request` trace event lists every part used with its version (`ask-owner-known-en v1`, …).
  The generation stays linked to the system prompt's version.
- **Pushing.** `uv run python scripts/langfuse_prompts.py` pushes every changed prompt as a new `production` version;
  `--list` and `--dry-run` work as before. The Dashboards page lists every prompt.
- **Changing a prompt.** Edit `basir/prompts.py`, run the script, and commit. `basir/ask/prompts.py` still exports the
  old names.

## Why the llama server still runs

The Ask chat runs on Claude Haiku 5.5 (`LLM_PROVIDER=anthropic`) and no longer uses llama.cpp. One feature still uses
it: the **picture check** ([30](30-smart-querying.md)). When two crops score close for "the red mug", the local
Gemma looks at the numbered crops and picks the one that matches. It runs on the GPU, costs nothing per check, and
takes about 1.5 s at most. The owner chose to keep it local. So the llama container (about 3.3 GB of GPU memory) stays
up for that check only. The Console's status dot reads **Picture check** instead of **LLM** when the chat runs on
Claude. With `LLM_PROVIDER=local`, the same server answers the chat too, as before.

## The camera kept switching

In the realme session at 14:28, the picture kept going from the back camera to the front one and back. The
option "Use the front camera for faces" was on, and the realme runs one camera at a time, so the page alternated.
Every 8 s it stopped the back camera and looked with the front one. Opening the cameras is slow on this phone, so
each look took about 4 s. Each look also told the laptop "front", which took it for a flip, so Basir said "I can see
you" again and again (14:32:10, 14:32:41, 14:33:20).

**Now** (the user's choice) a one-camera phone never switches by itself:
- the front camera runs only when you press **Flip**;
- your face is learnt at the first flip;
- the settings line says "This phone runs one camera at a time: press Flip to use the front camera".

The one short look left is "Learn my face again" from the back camera. It is marked `{"type": "camera", "look":
true}`, so the laptop pauses tracking but neither greets nor logs a flip. Phones that run both cameras keep the
silent front check.

Checked in Chrome against the real server, with a fake phone whose cameras cannot run together. Left alone for 25 s,
the page sent no camera message, and Flip still worked both ways.

## Why Basir did not ask about unsure objects

The same log has no object check at all. The timeline:
- Guidance was on from 14:29:47 until the phone disconnected at 14:34:36: three guided searches, each running up to
  its 120 s timeout.
- `TeachService.offer` returned at once while guiding.
- Before that, the phone was on the front camera, and objects are only checked on the back camera.

**Now** (the user's choice) objects are checked while guiding too, at `GUIDING_CHECK_HZ` (0.5 a second instead of
1), so guidance keeps its GPU time. The question still waits until guidance ends: an object that stayed centred and
near is asked about straight away then.

Two log lines make the timeline visible next time:
- "Guidance for … to … ended after … s (timeout | gone | stopped | replaced)";
- "Asked … about an object it is not sure of (guess …, … m)".

## A picture link without a picture

The same log has a 500 on `/memory/sighting.jpg?k=&…`. An object sighting with no keyframe was given a picture
link, and the empty id reached Postgres as a uuid. Now the answer leaves out the image for such a sighting, and the
route returns 404 for an empty id.

## Tests

- `tests/test_memory_store.py`: the name round-trip, and a name kept when the face is learnt again (Postgres).
- `tests/test_teach.py`:
  - asked once, not while busy, not on the back camera, again a day later;
  - greeted by name;
  - `who_is_here` includes the owner;
  - "who am I?" sees the known or unknown owner prompt;
  - a bare name after the question becomes `remember_my_name`.
- `tests/test_prompts.py`: every registry prompt is served from the code without Langfuse, and a Langfuse version is
  served. A broken placeholder falls back to the code's text. The push script pushes only the changed prompts.
- `tests/test_ui.py`: the Dashboards table lists every prompt.
- `tests/test_camera_flip.py`: no automatic look remains in phone.js; a `look` is passed on and not taken for a flip.
- `tests/test_teach.py`:
  - while guiding, objects are checked every 2 s;
  - a steady object is asked about once guidance ends;
  - a look to learn the face is not greeted.
- `tests/test_ask.py`, `tests/test_memory.py`: no picture link without a keyframe; an empty id gets a 404.
