# 43. The camera flip button

2026-12-13. A **Front camera** button on the streaming screen, next to Settings and Stop, flips the stream to the
selfie camera and back. Front pictures go to the face check only ([42](42-front-camera-and-unsure-objects.md)); the
space the back camera built stays valid, so flipping back carries on in the same coordinates.

## On the phone

- **Camera mode only.** In AR mode WebXR owns the back camera and the button is hidden.
- **Front camera:** the back camera stops (most phones open one camera at a time), the front camera opens and its
  picture is shown mirrored, as a selfie view is expected to look. The pictures sent are not mirrored.
  - Two pictures a second go out with `camera: "front"` and the phone's gyroscope `rotation` and `gravity`.
  - The button turns blue and reads **Back camera**. Pressing it reopens the back camera.
  - If the owner's face is not learnt yet, Settings → **Learn my face** now works from here too.
- **If a camera refuses to open,** the phone goes back to the one it had and says "Could not switch cameras."
- The phone waits for a back picture still being encoded before it switches, so the laptop never sees a back picture
  after it was told "front".
- A phone that runs one camera at a time never switches by itself (2026-12-14). The only short look left is
  "Learn my face again" from the back camera. It is marked `look`, so the laptop pauses tracking but does not greet.

## On the laptop

The phone sends `{"type": "camera", "facing": "front" | "back"}` on its stream socket; the laptop answers with the
same message.

- **Tracking pauses, it is not lost.** On "front", a colour-only phone's estimator pauses: a back picture waiting to
  be estimated is dropped, and nothing counts towards the 3 s loss rule.
- **The pose keeps turning.** Each front picture carries the gyroscope's rotation. The last back pose, turned by
  what the gyroscope measured since (position held), becomes the phone's current pose. Directions asked while the
  front camera is on still turn with the phone.
- **Faces get a place.** A front picture's pose is that pose turned half round about the camera's up axis (the
  selfie camera looks the other way), with intrinsics from a 70° field of view. The face check has no depth there,
  so a face's distance comes from its size: an adult face is about 16 cm across (`FACE_WIDTH_M`), so a 160 px face
  at a 500 px focal length is 0.5 m away. A known person seen on the front camera has their place updated, which
  "where is Ahmed?" uses.
- **Flipping back resumes.** The first back picture after the pause calls `FeatureTracker.resume(turn)`, with the
  gyroscope's turn between the last back picture and this one. The tracker then:
  - starts the loss clock again, so the phone gets the full 3 s to find its place before a new segment starts;
  - expects the camera at the last pose, turned by the gyroscope: the stored keyframes near it are tried, the same
    as re-joining after a drop;
  - judges the first pose against that expected pose, allowing a few pictures' walk (2 m) but only one picture's
    turn (45°), since the gyroscope measured the turn. Without a gyroscope any turn is allowed.
  - If no stored view matches within 3 s (the user walked somewhere new while on the front camera), a new segment
    starts, chained to the last pose by the gyroscope like any drop (docs/32), so the session stays one world.
- AR phones need none of this: WebXR keeps its own pose, and the front camera is not available in AR mode.

## Limits

- **Walking while on the front camera** is not measured: the position is held. Directions are right in angle but
  start from where the back camera last saw. After flipping back, the tracker re-joins its map if it recognises the
  place; otherwise the new segment's position is off by however far you walked.
- **A face's distance is rough:** children's faces, or a face turned sideways, read as further away than they are.
- The selfie camera's field of view is a guess (70°). Phones do not report it to the browser.

## Code and tests

- Phone: `flip()` and `#overlay-flip` in `basir/api/phone/phone.js` and `index.html`.
- Laptop: the `camera` control and `_front_frame` in `basir/api/ingest.py`; `ColourOnlyEstimator.pause` and
  `pose_now` in `basir/api/estimate.py`; `FeatureTracker.resume` in `basir/estimate/tracker.py`; the face's place
  from its size in `basir/people/service.py` (`position`).
- Tests: `tests/test_camera_flip.py` covers:
  - a 10 s flip that does not start a new segment, where a plain tracker does;
  - the jump check made from the gyroscope's turn;
  - the paused pose turning with the gyroscope;
  - the front picture's pose and the current pose;
  - the control message;
  - a face's place from its size.
