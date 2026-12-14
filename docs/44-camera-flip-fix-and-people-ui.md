# 44. The camera flip fixed, and people you can see

2026-12-14. On the realme C75 the **Front camera** button ([43](43-camera-flip.md)) gave a black, frozen picture, and
pointing the front camera at yourself did nothing at all. Both are fixed. Who Basir sees is now shown on the phone and
on the Console, and people can be introduced and forgotten by typing as well as by voice.

## Why the flip went black

The flip opened the front camera, played it, and then set the screen's `<video>` source to the same stream once more.
Setting `srcObject` again reloads the video element. The element had no `autoplay`, so it stayed paused: the screen
went black, and the front pictures sent to the laptop were drawn from that paused element, so they were black or
stale. The face check never found a face in them.

A second problem made it worse on Android: right after the back camera is stopped, the phone often refuses to open
the front one for a moment (`NotReadableError`). The flip gave up at once and fell back to the back camera, which then
went black the same way.

Fixed in `basir/api/phone/phone.js`:

- **`showStream(video, stream)`** is the only place that sets the screen's video source. It sets it once, plays it,
  and waits up to 2.5 s until frames really arrive.
- **`openFacing("back" | "front")`** opens either camera and tries 4 times, 350 ms apart, when the phone refuses for
  a moment. The last try asks for the front camera loosely (`ideal: "user"`), for phones that do not label it
  exactly. A refused permission is not retried.
- The flip, the automatic front look and the reopen after the page was in the background all use these two helpers.
- The video element now has `autoplay` too.
- While it switches, the flip button is disabled and its icon turns.

A browser check drives the phone page with two fake cameras: red for the back one, and blue for the front one, which
refuses its first open. After each press, both the picture on the screen and the pictures sent to the laptop have
the right colour. On the old code the picture was paused and black.

## You, on your own phone

The front camera mostly sees the person holding the phone. That face is learnt once as the phone's **owner** ([42](42-front-camera-and-unsure-objects.md)),
and Basir still never asks about it and never announces it among the people around you. It is no longer invisible:

- The owner's face is tagged **You**: a blue box over the camera picture and a blue **You** chip.
- **After a flip to the front camera**, the first time the owner is seen Basir says once **"I can see you."**
  («أراك.»). It waits while Basir is hearing, thinking, speaking, guiding or learning your face. It is said again
  only after the next flip.

## On the phone's streaming screen

- **Face boxes** over the camera picture, only for the camera on the screen (mirrored on the selfie view): green with
  the name for someone you introduced, amber **Someone new**, blue **You**.
- **Chips** above the captions: names first, then **You**, then how many faces are new.
- A blue **Front camera · faces only** badge in the top bar while the front camera streams.
- The bottom bar has **Settings · People · Front camera · Stop**. The flip button has a camera icon.

## The People sheet (phone)

The **People** button opens a sheet with:

- **In view now**: every face the laptop sees now, as You, a name, or Someone new.
- **Introduce the new face**: shown when a new face is in view. Type a name and, if you like, a relation, then
  Save. This is the same as saying "this is Ahmed": it takes the face Basir asked about, or else the biggest new face
  in view.
- **Introduced this session**: name, relation, "in view" or "seen 2 min ago", and **Forget**.
- **You**: whether Basir knows your face, and **Learn my face again** (needs the front camera on, from Settings or the
  flip button).

It uses three new messages on the stream socket: `people_list`, `introduce` and `forget_person`
(`basir/api/ingest.py`, `_control`). The list refreshes every 3 s while the sheet is open.

## The Console's People tab

- **In view now** (top, refreshes every 2 s): for every connected phone, which camera it streams, whether the owner's
  face is learnt, when faces were last checked, and each face in view: a crop from its picture, with its name, **You
  (the phone's owner)** or **Someone new**.
- **Name this face** on a new face: name and relation. This introduces that face, picked by its box, so you can name
  one person when several are in view.
- **People introduced** are grouped by session. Phone owners are unchanged.

New routes: `GET /partials/people/live`, `GET /people/live/{device}/{camera}/{index}.jpg`,
`POST /api/people/live/{device}/introduce`.

## In the server log

- `Phone <id> now streams its front|back camera` on every switch.
- Every 10 s while faces are checked: `Faces on <id>, last 10 s: 12 back + 6 front checks; faces seen: 3 known, 1
  unknown, 6 owner`.
- A warning when front-camera pictures are black (average brightness under 8 of 255): `the front camera gives no
  picture`. This is how the black flip would have shown up.

## Tests

- `tests/test_teach.py`: the owner is tagged You and is never asked about; "I can see you" is said once per flip,
  not while Basir is busy, and never on the back camera; faces in view and naming one by its box; the log summary
  and the black-frame warning.
- `tests/test_people.py`: the People sheet's list, introduce and forget over the stream socket; the flip tells the
  people service; the Console's In view now, the crops, and Name this face.
- `tests/test_camera_flip.py`: the screen's video source is set in one place, guarded; the video autoplays; the flip
  retries the other camera.
