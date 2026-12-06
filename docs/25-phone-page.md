# The phone page: ask, record, and keep streaming

The phone opens `https://<laptop IP>:18001` in Chrome (the Devices tab has the QR code). After
pairing, the page has three jobs:
- stream colour, depth and pose to the laptop;
- record a session on the laptop;
- ask Basir questions out loud.

The models all run on the laptop. The phone is a camera, a microphone and a speaker.

Code: `basir/api/phone/index.html`, `phone.js` (pairing, streaming, recording, robustness),
`ask.js` (Ask), with the shared `basir/api/static/ask/voice.js`.

## Ask on the phone

The **Ask Basir** card appears once the phone is paired. The AR overlay has the same controls
while streaming. Both share one connection (`/ws/ask/<device>`, with the token as the first
message) and one state, shown above the button:

| State | Shown | The button |
|---|---|---|
| idle | Ready · hold the button and ask (or "tap to start listening") | Hold to ask / Start listening |
| listening | Listening… | Release to send / Stop listening |
| hearing | Hearing you… (Whisper's live transcript below) | |
| thinking | Thinking… | Stop answer |
| speaking | Speaking… tap to stop | Stop answer |
| offline | Reconnecting to the laptop… | |

- **Hold mode** (the default): hold, talk, release.
- **Hands-free**: tap *Start listening* once and just talk. The speech service's voice activity
  detection ends each question by itself. The microphone is paused from the question until the
  answer has been spoken, so the phone does not hear its own speaker and interrupt itself; tap
  the button to stop an answer. The connection reconnects by itself while hands-free is on, and
  the screen stays on.
- **Language**: Auto (each question's own language), English or العربية.
- **Voice**: on, or off for text-only answers.
- **Vibration**: a short buzz on press and release, one when the answer starts, a double buzz on
  an error.

All four settings are remembered on the phone. Every question also shows up live on the
Console's **Conversations** tab ([Ask](24-ask-voice.md)).

## Recording a session (Phase 0b)

In an **AR stream**, tap **● Record**. The laptop writes every frame into a new folder in the
TUM RGB-D layout, so it replays like the TUM sequences and can be gated and DVC-tracked:

```
datasets/phone_<device>_<YYYYmmdd-HHMMSS>/
  rgb/<t>.jpg  depth/<t>.png  rgb.txt depth.txt groundtruth.txt
  associations.txt associations_with_gt.txt t_wall.txt intrinsics.json session.json
```

- **Colour** is the JPEG exactly as the phone sent it (640 px wide).
- **Depth** is 16-bit millimetres (`depth_scale` 1000 in `intrinsics.json`). It is upsampled
  with nearest-neighbour from the phone's 160×120 to the colour size, so distances are never
  blended across edges and one set of intrinsics fits both.
- **Poses** are ARCore's `T_world_cam` in OpenCV camera axes, written as TUM quaternions.
- **Timestamps** are the phone's own clock; `t_wall.txt` adds the laptop's receipt time.

Every text file is appended and flushed per frame. A crash or a Wi-Fi drop loses nothing already
written, and after a reconnect the phone resumes the **same** folder. Writing runs on a
background thread: if the disk falls behind (the USB drive), frames are dropped and counted
rather than slowing the stream. Frames without depth (a phone without the ARCore Depth API) or
without a pose are skipped and counted, and the phone says so.

The phone shows the frame count while recording. The Devices tab lists every recording, and
the same list is at `GET /api/recordings`. Replay one:

```bash
uv run python scripts/replay.py datasets/phone_realme-14_20261206-190000
```

Wire messages on `/ws/stream` (text frames, alongside the binary frames):
- `{"type": "record", "on": true, "session"?}`: start, or resume that session.
- `{"type": "record", "on": false}`: stop.
- `{"type": "record_status"}`: the current numbers.
- The answer to each is `{"type": "recording", "on", "session", "folder", "frames", "skipped_no_depth", "skipped_no_pose", "dropped", "seconds", "error"}`.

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
- Checked in Chrome with Playwright (a spoken question as the fake microphone):
  - hands-free goes Ready → Listening → Hearing you → Thinking → Speaking → Listening and answers;
  - the camera stream reports battery and its frame rate target;
  - restarting the Console mid-stream: the page showed *Reconnecting to the laptop… (the camera
    keeps running)* and was streaming again 5.6 s later at 9.7 frames/s, without re-pairing.
