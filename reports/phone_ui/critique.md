# Phone page critique (before)

Screenshots: `before/NN-state-{en,ar}.png`, 390x844 CSS px (device scale 2), Chrome headless with a stubbed laptop
(pairing replies, both websockets and a fake camera). The Arabic run sets the answer language to العربية, which is
what a user would do. States: connecting, pairing, ready (no AR / AR), Ask answer, error, streaming (listening,
answer + sighting, guidance, recording), AR paused.

Who uses it: people with low vision, voice first, in Arabic or English. Every visible control has to earn its place.
One primary action per screen, large targets, high contrast, and plain words. Technical detail goes behind a door.

## P0: blocks the main users

1. **Arabic never turns the page right-to-left.** Picking العربية changes the answer language only. The headings,
   buttons, status line ("Listening… just talk") and layout stay English and left-to-right (`07-stream-listening-ar`,
   `05-ask-answer-ar`). The answer text has `dir="auto"`, so it is the only thing that reads correctly. Fix: when the
   language is Arabic (or Auto on an Arabic phone), set `<html lang="ar" dir="rtl">` and translate the interface
   strings.
2. **Too many choices on the ready screen** (`04-ready-ar`): two start buttons, a paragraph about ARCore, then the
   Ask card with Hold to ask, Hands-free, Voice and three language buttons. That makes seven buttons and two
   paragraphs before the user has done anything. Fix: one primary **Start**, camera-only as a small secondary only
   when AR exists, and Ask with one big Hold to ask. Hands-free, voice and language move to Settings.
3. **Bottom-bar targets are under 48 px.** The overlay buttons are about 40 px tall with 14 px text, and they sit
   next to each other, so a missed tap lands on Stop or Record (`07`–`10`). Fix: at most two bottom buttons,
   each at least 56 px tall.
4. **Things that cost the user when tapped by mistake sit next to things used all the time.** In the overlay, Record
   and Stop are next to Language and Voice. Fix: Record goes into Settings. Stop stays, at a distance from
   everything else.

## P1: clutter and duplicates

5. **Duplicated controls.** Record appears twice (card `#record`, overlay `#overlay-record`), Stop twice (`#stop`,
   `#overlay-stop`), voice twice (`#mute`, `#overlay-mute`) and language twice (three-way segment `#ask-lang` plus the
   overlay cycle button `#overlay-lang`). The sighting and the heard/answer text are drawn twice too, but only one
   copy is ever visible, so those are fine. Fix: one settings panel, used from both the card view and the stream
   view. It moves into the overlay while streaming, because AR's DOM overlay shows only that subtree.
6. **The streaming card is mostly hidden and mostly technical** (`11-ar-paused`). The overlay covers it while
   streaming. When it does show (AR paused), half the screen is six tiles of frames/s, latency, target frame rate and
   frame count. Fix: the card shows only the state, Resume (primary) and Stop. The numbers go to
   Settings → Technical status.
7. **Technical text in the always-visible top bar**: "Streaming · 9.0 frames/s · latency 85 ms" means nothing to the
   user. Fix: plain words ("Streaming · depth from the phone" / "Streaming · depth estimated by the laptop"), with the
   numbers in Settings.
8. **Lecturing about ARCore.** On AR phones the ready card explains Google Play Services for AR. On phones without
   AR (`03-ready-no-ar`) it says the browser has no WebXR and suggests another phone. Neither helps a blind user
   start. Fix: say nothing about AR when it is unsupported. Put the ARCore note under Technical status.
9. **Device id in the header** ("Linux · phone-k3q9") is debug information on every screen. Fix: move it to
   Technical status.

## P2: legibility and feedback

10. **The guidance cue is tiny.** The direction arrow is a 24 px glyph in a pill (`09-stream-guide`). The same
    sentence also appears twice: in the guide card and as the answer caption. Fix: a bigger arrow (40 px+) now.
    A full-screen guidance view (big arrow, instruction, distance, mini-map, Re-plan / I'm lost / Stop) gets a
    placeholder, wired later.
11. **Captions over a bright camera.** The captions sit on `rgba(0,0,0,.6)`, which is weak over bright scenes (the
    fake camera is the worst case). Fix: `.78` black, 18–20 px answer text.
12. **Base type is 16 px.** For low vision, use 18 px for body text and 20 px for the answer. The 13 px uppercase step
    labels are fine as decoration but should not carry meaning alone.
13. **Contrast numbers** (WCAG, against `#1b1e22`): body `#e6e7e8` ≈ 13.5:1, muted `#9aa0a6` ≈ 6.3:1, accent `#60a5fa`
    ≈ 6.6:1, dark text on the accent button ≈ 7.4:1. All pass AA. Keep them. Do not lower the muted grey further.
14. **The voice bubble is 104 px**, which is fine. It could be 120 px since it is the main action while streaming. Its
    state pill ("Listening… just talk") is the most useful line on screen and should be the largest caption.

## What the overlay must show while streaming

From top to bottom, and nothing more:

- **Top bar**: one plain status line (streaming / reconnecting, plus where the depth comes from) and a red **REC**
  badge only while recording.
- **Warning banner** only when there is something to do (battery low, phone hot).
- **Stage**: the guide card when guiding (big arrow + one sentence), the sighting photo after a "where is" answer,
  what Basir heard, the answer, the state pill and the voice bubble.
- **Bottom bar**: **Settings** and **Stop**, both ≥ 56 px. Language, voice, hands-free, record and technical status
  live in Settings.

## One primary action per state

| State | Primary | Everything else |
| --- | --- | --- |
| Connecting | none (wait) | none |
| Pairing | none (approve on the laptop); the code is the hero | none |
| Ready | **Start** (AR if supported, else camera) | "Camera only" link when AR exists; Ask: Hold to ask |
| Streaming | **voice bubble** (just talk) | Settings, Stop |
| AR paused | **Resume** | Stop |
| Error | **Try again** | none |
| Guidance (planned) | **arrow + instruction** | Re-plan, I'm lost, Stop |
