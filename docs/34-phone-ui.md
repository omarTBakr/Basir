# The phone page, decluttered

The phone page (`basir/api/phone/`) is used by people with low vision, mostly by voice, in Arabic or English. The
review (`reports/phone_ui/critique.md`, screenshots in `reports/phone_ui/before/` and `after/`, 390x844, both
languages) found a page built for the developer. It showed seven buttons before the first tap, duplicated
controls, small targets, technical numbers in view, and no right-to-left layout for Arabic. [25](25-phone-page.md)
describes what the page does. This page covers how it looks.

## The critique, short

1. **Arabic did not turn the page RTL.** Only the answer text followed the language.
2. **Too many choices**: two start buttons, an ARCore paragraph, Hold to ask, Hands-free, Voice and three language
   buttons, all on the ready screen.
3. **Bottom-bar targets about 40 px.** Record and Stop sat next to Language and Voice.
4. **Duplicates**: Record, Stop, voice and language each appeared in both the card and the stream overlay.
5. **Technical status in view**: frames/s and latency in the top bar, and six stat tiles on the streaming card.
6. **Weak guidance cue**: a 24 px arrow, and its sentence repeated as the answer caption.

## What changed

| Before | After |
| --- | --- |
| Two start buttons + AR explanation | One primary **Start**: AR when the phone supports it, else the camera. On AR phones, "Camera only (no depth)" is a small link. With no WebXR AR, the page says nothing about AR |
| Hands-free, Voice, 3 language buttons on the Ask card; Language, Voice, Record in the overlay | One **Settings** panel (header button, and the overlay's bottom bar): language, spoken answers, hands-free, record, and a collapsed **Technical status** (device, frames/s, latency, depth, target fps, battery, ARCore note). The panel moves into `#overlay` while streaming, because WebXR's DOM overlay shows only that subtree |
| Overlay bottom bar: Language · Voice · Record · Stop (≈40 px) | **Settings** and a red **Stop**, at opposite ends, 56 px tall |
| Top bar: "Streaming · 9.0 frames/s · latency 85 ms" | "Streaming · depth from the phone", or **"Streaming · depth estimated by the laptop"** when there is no phone depth (camera, or AR without depth sensing); red REC badge while recording |
| Streaming card: 6 stat tiles, Resume, Record, Stop | Only seen when AR is paused: the state, **Resume** (primary), Stop |
| LTR always | Arabic (picked, or Auto on an Arabic phone) sets `<html lang="ar" dir="rtl">` and translates the interface (`window.BasirI18n` in `phone.js`, `data-i18n` attributes, `textContent` only) |
| 16 px body, 104 px bubble, `.6` caption backing | 18 px body, 20 px answer, every button ≥ 48 px (main ones 56–72 px), 120 px bubble, `.78` caption backing. Colours unchanged; they already pass AA (text 13.5:1, muted 6.3:1, accent 6.6:1) |
| 24 px guide arrow; its sentence also shown as the answer | 44 px heavy arrow; a spoken guide line equal to the card's text is not repeated |

**Directions: four soft arrows (2026-12-08).** The earlier guidance view (big arrow, text, distance, mini-map,
Re-plan, I'm lost) and the small guide card covered the camera and said too much. It is gone. While the laptop
guides the user, and only then, `#guide-arrows` shows four rounded chevrons over the camera: `#arrow-forward` at the
top, `#arrow-left` / `#arrow-right` at the middle edges and `#arrow-back` at the bottom.

- Unlit arrows are faint (12 % white). The one to move towards is yellow with a slow glow. The phone buzzes briefly when
  the lit arrow changes.
- On "found", the arrows go out and the screen edge turns green; the found object's outline is drawn as before.
- The **laptop picks the arrow**, not the phone: `basir/guidance/session.py::choose_arrow` turns the bearing (or the
  path's heading error) into `forward` (|bearing| ≤ 30°), `left` / `right`, or `back` (> 135°), with 10° hysteresis so
  the arrow does not flicker at a boundary. Every `guide` event carries `"arrow"`.
- The overlay is `dir="ltr"`, so left and right stay physical in Arabic.
- The spoken line still plays, and it also goes to a visually hidden `aria-live` region `#guide-sr` for screen readers.
- One small **Stop** (`#guide-stop`) ends the guidance.
- The phone's compass, the mini-map and its drawing code were removed with the view.

**Calibrate distance (colour-only).** In camera mode, Settings shows `#calibration`: enter a distance (default 2 m),
stand that far from a flat wall, aim at it and tap **Measure**. See [docs/32](32-colour-only.md#gravity-and-distance-calibration).

**Kept:** the websocket protocols and every element ID that the scripts use, except the removed overlay duplicates
(`#overlay-lang`, `#overlay-mute`, `#overlay-record`) and the renamed guide-card spans. There is still no
`innerHTML` (`tests/test_security_xss.py`).

## Re-rendering the screenshots

The screenshots come from a Playwright script that serves `basir/api/phone/` from a local HTTP server and stubs the
laptop: the pairing replies, both websockets, and Chrome's fake camera and microphone. It then drives each state in
English and Arabic. The script is not kept in the repo. To check a change by hand, run the Console, open the phone
page on a phone, and pick العربية in Settings.
