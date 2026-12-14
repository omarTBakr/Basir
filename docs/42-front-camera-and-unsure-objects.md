# 42. The front camera for faces, and objects Basir is not sure about

2026-12-13. Two additions to people and objects ([41](41-people-and-session-lifetime.md)):
- The phone can also use its **front (selfie) camera**, for faces only.
- Basir **asks about objects it cannot name** and remembers what you call them for the session.

## The front camera for faces

**Settings → Front camera for faces → Use the front camera.** The selfie camera looks for people next to you, such
as someone sitting beside you or walking with you, while the back camera keeps looking ahead.

- **Faces only:** front pictures are sent with `camera: "front"` in the frame header.
  - The laptop runs only the face check on them.
  - They are never shown on the Live tab, mapped, remembered as keyframes or recorded.
  - A face on them gets a rough place: the back camera's pose turned half round, and a distance from the face's
    size ([43](43-camera-flip.md)).
- **Both cameras, or one at a time:** the phone first tries to open both cameras at once.
  - It keeps both only when the front picture is not black, the back camera is still live and the back picture is
    still moving. Many Android phones refuse a second camera, and the browser then stops or freezes the first.
  - **Otherwise the front camera runs only when you press Flip** ([43](43-camera-flip.md)). Your face is learnt at
    the first flip. "Learn my face again" from the back camera takes one short look (about 4 s).
  - Until 2026-12-14 the phone alternated instead: every 8 s it stopped the back camera and looked with the front one.
    On the realme each look took about 4 s, so the picture kept switching. That is gone ([45](45-owner-name-and-versioned-prompts.md#the-camera-kept-switching)).
  - The settings line says which of the two modes the phone uses.
- **AR mode:** WebXR owns the back camera. Without a second camera the option is not available in AR mode; use
  Camera mode.
- **Announcements:** someone you introduced who appears on the front camera is announced as "Your brother Ahmed is
  **next to** you" (the back camera says "in front of you"). "Who is here?" and introductions use both cameras.

### Your own face (the owner)

The front camera mostly sees whoever holds the phone. The first time the front camera runs, Basir says "Hold the
phone in front of your face for a few seconds, so I learn it is you."

**How it learns the face:**
- For 4 s the phone sends front pictures marked `enrol`.
  - In one-camera-at-a-time mode, it stays on the front camera for those 4 s.
- The laptop keeps up to 6 views of the biggest face, which must be at least 80 px across.
- A view must look like the earlier ones, so a person behind you is not learnt.
- At least 3 views are needed; otherwise Basir says it could not see your face.

After that, faces that match the owner are dropped on **both** cameras: Basir never asks about, announces or tags
the person holding the phone.

**Where it is kept:**
- The owner's face is kept **across sessions**, per phone, in the `owners` and `owner_faces` tables. It's the one
  thing a session's end does not erase.
- **Learn my face again** in Settings replaces it.
- The Console's **People tab → Phone owners** shows it, with **Remove**.

## Objects Basir is not sure about

While the phone streams, the laptop looks at one frame a second (`UNSURE_CHECK_HZ`) with OWLv2, the catalogue's
detector, which is already loaded.

- **What OWLv2 returns:** every box, its *objectness* (how much it looks like a thing) and its best catalogue noun.
- **What counts as unsure:** a box that is clearly a thing (objectness ≥ `UNSURE_OBJECTNESS`, 0.3) but with no noun
  that fits (score below `CATALOGUE_MIN_SCORE`, 0.25). Also excluded:
  - a person or a hand;
  - a box smaller than 0.5 % or larger than 25 % of the frame (crumbs, walls);
  - a box mostly inside a named box.
- **When Basir asks:** when such an object is
  - in the middle of the view,
  - near (≤ `UNSURE_NEAR_M`, 1.5 m, when the frame has depth),
  - and in view for `UNSURE_ASK_AFTER_S` (2 s).

  It asks at most once every `UNSURE_ASK_COOLDOWN_S` (2 min), never while answering, guiding or waiting for an
  answer about a person. While guiding it still checks, once every 2 s, and asks once guidance ends:
  - "I'm not sure what this is in front of you. What is it?"
  - With a weak guess: "Is this a kettle, or something else?"
- **Your answer** ("it's my blood pressure monitor", «ده جهاز الضغط») calls `name_object`.
  - It saves a catalogue object with your name for it and the English label (`name_en`, which where-questions
    match), its picture, its place and a sighting.
  - "I don't know" or "skip" calls `skip_object`, and that object is not asked about again this session.
- **"What is this?"** («ايه ده؟») calls `what_is_this` and names the object in the middle of the view, if it is
  sure. Otherwise it says it is not sure and asks you, as above.
- **Recognising it again:** each unsure box is cropped and embedded with SigLIP 2 (about 6 ms on the GPU).
  - A crop like one of the session's taught objects (cosine ≥ `TAUGHT_MATCH`, 0.85) is that object. Basir updates
    its last-seen time and place and adds a sighting, so "where is my blood pressure monitor?" answers from it.
  - Up to 6 looks of each object are kept, all different, so other angles match too.
- **Console:**
  - **On the Objects tab:** a taught object shows your name for it and "named by you", with Remove.
  - **Clear catalogue** keeps taught objects.
  - **When the session ends:** taught objects are erased with the session's other objects.

Cost on the RTX 4060: about 63 ms for one OWLv2 check, plus about 6 ms for the crops, once a second: about 7 % of
the GPU. OWLv2 adds no memory, because the catalogue already holds it (0.32 GB).

**Calibration:**
- **The thresholds:** set on 40 stored keyframes. At objectness ≥ 0.3, 6 of the 40 had an unsure object, among them
  a ruler stand, a webcam (OWLv2's guess: "power bank"), a music stand and a toilet roll (its guess: "mug").
- **The 25 % cap:** drops big unnamed boxes such as a whiteboard and a monitor.
- **`TAUGHT_MATCH` 0.85:** a starting point, not yet measured on phone walks.

## Hold to talk: one transcript socket per press

Found in the 2026-12-13 test on the realme. On release, hold to talk sends `end`, and the speech service transcribes
and **closes** its socket. The next press sent audio to the closed socket, which ended the whole Ask connection.

The Console's `Transcript` (`basir/ask/speech.py`) now opens a new socket at the next audio and goes on relaying
events from it, with the language chosen in between.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `UNSURE_OBJECTS` | `true` | Ask about objects Basir cannot name, and learn what you call them |
| `UNSURE_CHECK_HZ` | `1` | Object checks a second per streaming phone (`0` = off) |
| `UNSURE_OBJECTNESS` | `0.3` | OWLv2 objectness from which an unnamed box counts as an object |
| `UNSURE_NEAR_M` | `1.5` | Only an object this close makes Basir ask |
| `UNSURE_ASK_AFTER_S` | `2` | In the middle of the view this long: Basir asks (`0` = never asks) |
| `UNSURE_ASK_COOLDOWN_S` | `120` | At most one such question this often |
| `TAUGHT_MATCH` | `0.85` | SigLIP 2 cosine at which a crop is an object you taught |

The front camera's timing is on the phone (`basir/api/phone/phone.js`): `FRONT_HZ` 2 (both cameras) and `ENROL_MS`
4000 (learning your face).

## Limits and next steps

- **Whether the realme runs both cameras at once is not known yet.** The phone decides by itself and says which
  mode it uses; the live test shows it.
- **Unsure objects need a noun list.** A thing the catalogue has a noun for but OWLv2 scores low is "unsure" too.
  The guess phrasing covers that.
- **Naming a whole object by appearance (SigLIP 2) is approximate.** Two similar mugs can match each other. The
  place, the sighting nearest to where you are, decides among them in where-questions.
