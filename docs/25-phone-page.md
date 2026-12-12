# The phone page: ask, record, and keep streaming

The phone opens `https://<laptop IP>:18001` in Chrome (the Devices tab has the QR code). After
pairing, the page has three jobs:
- stream to the laptop: colour from the camera (the mode used for now), or colour, depth and
  pose with WebXR AR;
- record a session on the laptop;
- ask Basir questions out loud.

The models all run on the laptop. The phone is a camera, a microphone and a speaker.

Code: `basir/api/phone/index.html`, `phone.js` (pairing, streaming, recording, robustness),
`ask.js` (Ask), with the shared `basir/api/static/ask/voice.js`.

## Ask on the phone

### The bubble (while streaming)

A stream (camera or AR) fills the screen with the camera. Basir's mic **bubble** sits centred at
the bottom, just above the controls, so it never covers what the camera sees.
- **It listens all the time:** no button to hold. The speech service's voice activity
  detection ends each question by itself.
- **Captions** above the bubble show what Whisper heard and the answer, which is also spoken.
- **Talking over an answer interrupts it,** whether you ask something new or just chat:
  - the answer's volume drops as soon as you start talking;
  - the laptop stops the answer once Whisper hears real words that aren't the answer coming
    back out of the speaker; that echo is ignored ([Ask, step 5](24-ask-voice.md)).
- **Tapping the bubble** stops an answer, or, when nothing is playing, mutes and unmutes the
  microphone.

The bubble is a **voice orb** (`basir/api/phone/orb.js`, drawn on a canvas): a glassy sphere
with blue liquid inside and a white crest, with a halo that grows with the sound.

| Orb | State |
|---|---|
| calm liquid, gentle swell | Listening… just talk |
| waves follow your voice | Hearing you… (live transcript above) |
| liquid sloshes slowly up and down | Thinking… |
| waves follow Basir's voice | Speaking… talk or tap to interrupt |
| grey and still, 🔇 | Microphone muted · tap the orb |
| orange, ⚠ | Reconnecting to the laptop… |

The bottom bar has **Settings** and **Stop**. Settings holds the answer language, spoken answers,
hands-free, **● Record** and the technical status (frames/s, latency, depth, battery). The top bar
says where the depth comes from ("depth estimated by the laptop" without phone depth) and shows a
red **REC** while recording. Layout and the Arabic right-to-left mode: [34](34-phone-ui.md).

### The Ask card (not streaming)

Below the streaming buttons, the **Ask Basir** card works without a stream:
- **Hold mode** (the default): hold, talk, release.
- **Hands-free** (in Settings): it listens all the time, like the bubble.

The language and voice settings are shared with the bubble and remembered on the phone.
**Vibration** marks a press, the start of an answer, an interruption and errors. Every
question also shows up live on the Console's **Conversations** tab ([Ask](24-ask-voice.md)).

## Recording a session (Phase 0b)

In any stream, tap **● Record**. The laptop writes every frame into a new folder in the TUM
RGB-D layout, so it replays like the TUM sequences:

```
datasets/phone_<device>_<YYYYmmdd-HHMMSS>/
  rgb/<t>.jpg  depth/<t>.png  rgb.txt depth.txt groundtruth.txt
  associations.txt associations_with_gt.txt t_wall.txt intrinsics.json session.json
```

- **Colour only for now.** The camera stream sends colour only: no depth, no pose, no camera
  intrinsics. Its recordings fill `rgb.txt` and `t_wall.txt` only, `session.json` says
  `"intrinsics": "unknown (camera mode)"`, and `replay.py` plays them, reporting "colour only".
  That is all Phase 1 needs (keyframes, SigLIP 2 embeddings, detection and masks run on colour;
  see [26](26-memory.md));
  depth and poses matter again for 3D positions and guidance (Phase 3). An AR stream adds the
  rest. Frames with depth go into `depth.txt` and `associations.txt`, frames with depth and a
  pose into `associations_with_gt.txt`, which is what the Phase 0 gate replays.
- **Colour** is the JPEG exactly as the phone sent it (640 px wide).
- **Depth** is 16-bit millimetres (`depth_scale` 1000 in `intrinsics.json`). It is upsampled
  with nearest-neighbour from the phone's 160×120 to the colour size, so distances are never
  blended across edges and one set of intrinsics fits both.
- **Poses** are ARCore's `T_world_cam` in OpenCV camera axes, written as TUM quaternions.
- **Timestamps** are the phone's own clock; `t_wall.txt` adds the laptop's receipt time.

Every text file is appended and flushed per frame. A crash or a Wi-Fi drop loses nothing already
written, and after a reconnect the phone resumes the **same** folder. Writing runs on a
background thread: if the disk falls behind (the USB drive), frames are dropped and counted
rather than slowing the stream.

The phone shows the frame count while recording. The Devices tab lists every recording with
what it holds (colour only, or colour, depth and pose); the same list is at `GET /api/recordings`. Replay one:

```bash
uv run python scripts/replay.py datasets/phone_realme-14_20261206-190000
```

Wire messages on `/ws/stream` (text frames, alongside the binary frames):
- `{"type": "record", "on": true, "session"?}`: start, or resume that session.
- `{"type": "record", "on": false}`: stop.
- `{"type": "record_status"}`: the current numbers.
- The answer to each is `{"type": "recording", "on", "session", "folder", "frames", "depth_frames", "pose_frames", "colour_only", "dropped", "seconds", "error"}`.

## Staying connected

- **Wi-Fi drops or the laptop restarts.** The camera (or AR session) keeps running and the page
  reconnects, retrying with growing waits for up to 3 minutes. The laptop accepts the new,
  token-verified connection and closes the stale one (close code 4001), instead of refusing it.
  If another tab takes over, the old page says so instead of fighting it.
- **Screen.** It stays on while streaming or listening hands-free (Screen Wake Lock), and the
  lock is taken again when the page comes back.
- **Frame rate.** It adapts every 2 s. It drops by 30 % when the laptop's latency is over
  600 ms, the upload backs up (over 256 kB waiting) or the phone reports serious CPU pressure.
  It rises by 0.5 frames/s when the latency is under 300 ms. Range: 1 to 5 frames/s in AR, up
  to 10 with the camera. The target is shown on the phone.
- **Battery and heat.** Battery level, charging and CPU pressure (Compute Pressure API, where
  Chrome offers it) are sent every 10 s. The Devices tab shows them. The phone warns under 20 %
  battery when not charging, and when it runs hot.
- **Backgrounding.** Android ends an AR session when the page leaves the foreground. The page
  keeps the connection and any recording, and shows **Resume AR stream** (starting AR needs a
  tap). The camera-only stream reopens the camera by itself on return.

## Tests

- `tests/test_recorder.py`:
  - a recording replays through `TUMDatasetSource` (depth in metres at the colour size, poses,
    intrinsics) and resuming appends;
  - session ids are tied to their device;
  - record on/off over the stream, pausing on disconnect, phone status on the Devices tab;
  - a token-verified reconnect replaces a stale connection, and an unauthenticated one is still
    refused.
- `tests/test_ask.py`: barge-in on new words, not on a noise alone; the answer's echo is
  ignored; a new question replaces the answer; talking while the last answer still plays sends
  `stop_audio`, once.
- Checked in Chrome with Playwright, using spoken questions as the fake microphone:
  - colour-only stream with the bubble: "Where are my keys?" went Listening → Hearing you →
    Thinking → Speaking. "Never mind, what can you do?", said over the answer, stopped it
    (`barge_in` on the Conversations tab) and was answered next. The 344 frames recorded in the
    meantime (colour only, 40 s, 2.8 MB) replay with `scripts/replay.py`;
  - hands-free goes Ready → Listening → Hearing you → Thinking → Speaking → Listening and answers;
  - the camera stream reports battery and its frame rate target;
  - restarting the Console mid-stream: the page showed *Reconnecting to the laptop… (the camera
    keeps running)* and was streaming again 5.6 s later at 9.7 frames/s, without re-pairing.

**2026-12-12:** Settings has *Directions you hear and feel* (guidance sound and vibration, Try the cues) and
*Guided test walk* (a scripted, recorded walk for scoring): see [docs/40](40-guided-walks-and-cues.md).
