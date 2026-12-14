# 52. Find answers that check themselves

2026-12-14. Four failures from the realme session of 21:42–21:51:
- **Wrong thing outlined.** A plain "where is X" was never checked:
  - the picture check ([30](30-smart-querying.md)) ran only when the question described the object;
  - most answers came from places remembered by the background scan ([33](33-objects-guide.md)), which were
    never checked at all;
  - SAM 2 then outlined whatever box came back.
- **"I haven't checked where X is."** 7 of the 23 turns called no tool. They were follow-ups ("how far is it?") that
  matched none of the locating words, so the model answered from the history.
- **A taught object not used.** "This is my bed" stored the label "my bed". "Where is the bed?" looked up sightings
  labelled "bed" only.
- **Wrong place or direction.** That one is mostly the tracker and the map, the next branch.

## Every answer is checked before it is said

[locator.py](../basir/memory/locator.py), with the existing picture check (the local Gemma looks at numbered crops and
picks one, or none; `picture-check` prompt, unchanged).

**Remembered places.** The crops of up to 3 remembered places, from their keyframes, go to the check
(`_verify_remembered`).
- **pick:** that place goes first; `checked = confirmed`.
- **none:** those sightings are marked stale, and the keyframe search runs as for a new question.
- **timeout or error:** the remembered answer stands, unchecked.

**The keyframe search.** When nothing checked it yet (a plain question, or a described one whose close-call check was
skipped), the best 4 distinct crops are checked (`_confirm`).
- **pick:** that crop goes first; `confirmed`.
- **none:** `checked = unsure`, and the tool's message tells the model to say where it probably is, but that it is
  not sure.

**The mask.** SAM 2's mask is used for the position and drawn on the phone's picture only if it looks like one object
in its box (`mask_ok` in [locate3d.py](../basir/spatial/locate3d.py)): at least 12 % of the box, not more of it
outside the box than inside, and its largest piece at least 60 % of it. Otherwise the position comes from the box and
the picture shows the box only.

**Measured live** on the session's 647 keyframes, six typed questions (bed, chair, mug, mouse, laptop, door):
- **Time:** the check ran on every answer and added about 1 s per answer (2.5 s → 3.6 s typed).
- **Changed answers:** it changed the chosen object for the mug (now a clearly segmented mug) and the laptop (a real
  laptop, though only a corner of the frame).
- **Unchanged:** the other four answers kept the detector's choice.

## "No, that's not it"

A new tool, `wrong_object`, is offered only within 3 minutes of a find, and forced first when the question says the
answer was wrong (`says_wrong_object`: "that's not it", "wrong one", «مش هو», «غلط»).
- `MemoryLocator.reject` remembers that place (world, position, keyframe) for this object, and marks the stored
  sightings there stale.
- The search then runs again and returns the next place, with "The place found before was the wrong object and is
  forgotten" in its message.

## No more "I haven't checked"

[session.py](../basir/ask/session.py):
- **Follow-ups search.** Within 3 minutes of a find, a question like "how far is it?", "is it on my left?" or «بعيد؟»
  (`follows_up`) forces `find_object`. So does a question naming a catalogue object ("is the bed near the door?",
  `names_known`). Either way the user gets a fresh direction.
- **The last search is in the prompt.** A versioned part, `hint-last-search`, gives the object, when it was seen, its
  directions and the check.
- **The answer guard.** A round that calls no tool and says it did not look ("haven't checked", «لم أبحث»,
  `didnt_look`) gets one more round with the search required. The sentence may already have been spoken; the real
  answer follows.
- **`ask-system` v3** (EN and AR):
  - never say you have not checked: search;
  - `checked = unsure` means say you are not sure;
  - call `wrong_object` when corrected;
  - search again for follow-ups.

## Taught names

- `name_object` stores the bare noun ("my bed" → label "bed", the user's words kept as the name: `bare_label`).
- `_remembered` also searches this session's taught objects whose label names the same thing (`same_thing`: "bed" ↔
  "my bed", "wallet" ↔ "red wallet"), and lists them first.
