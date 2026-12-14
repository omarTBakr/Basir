# 50. The two UIs reviewed and polished

2026-12-14. A review of the Console (laptop) and the phone page, then one shared look for both and fixes for what
got in the way. Basir's user is blind or has low vision, so on the phone the spoken and felt feedback (answers,
warnings, the direction cues) stays the main channel. Nothing added here needs sight to work. The visual changes are
for users with some sight, for helpers, and for screen readers (TalkBack).

This is a restyle. No flow changed: every element id, data attribute and class that the scripts and tests use is
kept, and so is the JS behaviour.

## How it was checked

An isolated preview ran from this branch's worktree: Console on 127.0.0.1:18100, the phone listener on
127.0.0.1:18101. It used its own data folder and keyframe folder, its own Postgres database (`basir_ui_preview`) and
`PERCEPTION_MODEL=stub DEVICE=cpu`, so it stayed off the GPU. The LLM and speech URLs pointed at closed ports, so
the real server and the real phone were never touched. Playwright drove Chrome with a fake camera (a canvas stream)
and a silent microphone. It paired a test device on the preview, which was revoked afterwards.

Screens captured, before and after:
- **Console**: every tab, in light and dark, at 1440×900; keyboard focus after four Tabs; the narrow layout at
  800 px.
- **Phone**: pairing, ready, streaming, an answer shown, guiding (one arrow lit), Settings (top and bottom), the
  People sheet and keyboard focus. Each at 412×915 in English and Arabic (right to left), and at 360×800 in both
  languages.

The answer and guiding states were set in the page (caption text, one arrow lit), because the preview has no speech
service or vision models. The red caption "The laptop's speech service is not running" in some phone shots comes
from that set-up, not from a bug.

Not checked: a real Android phone, TalkBack itself, WebXR AR mode (the preview has no AR), and Chrome's text-scaling
setting on a phone. Each needs the real phone (see "Still open").

## Findings

### Phone page

1. **Stop could be pushed off the screen.** The bottom bar sized its buttons by flex-basis. With the flip button
   shown, Stop was cut off at the right edge at 360 px in English, and at the left edge in Arabic even at 412 px.
   Stop is the most important control on the screen.
2. **Tap targets below 48 px.** The "Use the front camera" checkbox was the browser default, about 13 px. The
   Forget buttons in the People sheet were 44 px.
3. **TalkBack heard English in Arabic.** The voice bubble's label, the Directions region, the walk card, the
   language group, the People inputs and the alt text of the "where it was seen" picture were hard-coded in English.
   `applyLang()` only translated visible text and placeholders.
4. **On and off were shown only by colour and a word.** Toggles ("Spoken answers: on") differed only by a dark-blue
   fill. The chosen language in the segmented control had only a thin blue border.
5. **The focus ring was white and on buttons only.** Inputs, the select and the checkbox had none. White is hard to
   see over a bright camera picture.
6. **Nothing listened to `prefers-reduced-motion`.** The lit arrow pulses, the flip icon spins, the orb bounces with
   the sound and its liquid keeps moving.
7. **Fixed pixel font sizes everywhere.** The phone's font-size setting did not change them.
8. **The sheets did not look like sheets.** Settings and People had no handle, and the title and Close scrolled
   away, so a long Settings list had no way back to Close without scrolling up. Section headings were small and grey
   at 15 px.
9. **The "back" arrow sat behind the state line** ("Speaking…") while guiding.
10. **No logo**, and a plain heading on the pairing and ready screens. The pairing code had no frame.
11. Answer captions were 20 px with tight padding. The question heard looked the same as the answer.

### Console

1. **Contrast failures (WCAG AA 4.5:1 for text):**

   | Pair | Before | After |
   | --- | --- | --- |
   | Dark mode primary button, white on `#60a5fa` | 2.54 | 8.52 (dark text on `#7fb0ff`) |
   | Light mode "pending" chip | 2.91 | 5.44 |
   | Light mode current tab, `#2563eb` on `#dbeafe` | 4.24 | 5.61 |
   | Light mode "running" chip | 4.24 | 5.61 |
   | Control edges (inputs, buttons; 3:1 for non-text) | 1.3 | 3.3 light, 3.65 dark |

2. **Form fields were unstyled.** In dark mode, Guide me's label field and the Objects filters were light grey boxes
   with dark text. Selects looked different on every tab.
3. **Status dots used colour only, and a down service looked the same as an unknown one.** In the top bar, "Speech"
   with its service down showed the same grey dot as "no data". A screen reader heard only "Speech".
4. **No landmark or skip link.** The sidebar was an `<aside>` of links. A keyboard user tabbed through 13 tabs to
   reach the page, and screen readers read the icon glyphs ("black circle Live").
5. **Two style systems.** The Ask and Conversations tabs defined their own `.badge` and `.dot` with fixed colours
   (`#16a34a33`, `#dc2626`) and used a `--surface-2` variable that did not exist. Chips looked different from the
   rest of the Console.
6. **Selected states were weak.** The segmented controls (Live's view, the 3D map's source, Summary and Full UI)
   showed the choice with a pale fill only.
7. No `prefers-reduced-motion` handling (the waiting pulse), and focus was the browser default.
8. Cards, tables and buttons each had their own radius (6, 7, 8, 9 px) and padding.

### Kept on purpose

- The Console loads htmx and the QR-code generator from jsDelivr. That was there before this work. The rule for this
  work was "no new external dependencies", so they stay. Without the internet the Console's tabs do not refresh. Worth
  vendoring later.
- The sidebar's planned-tab chip keeps its roadmap number, because `tests/test_tabs.py` pins it.
- The phone page stays dark only. It sits over a camera picture, and the dark scrims keep text readable on any
  scene.

## What changed

### Shared design tokens: `basir/api/static/tokens.css`

One file of CSS variables for both UIs:
- colours for light and `[data-theme="dark"]`: `--bg`, `--surface`, `--surface-2`, `--text`, `--muted`, `--border`,
  `--border-strong`, `--accent`, `--on-accent`, `--danger`, `--focus`, and status pairs (`--ok`/`--ok-bg` and so on);
- a type scale in rem (`--text-xs` to `--text-3xl`) and the font stacks;
- spacing on a 4 px grid (`--space-1` to `--space-6`);
- radii (`--radius-sm` to `--radius-xl`, `--radius-pill`), tap sizes (`--tap` 48 px, `--tap-lg` 56 px), the focus
  ring width and shadows.

All the old variable names (`--ok-bg`, `--running`, …) are kept, so templates and `guide.js` work unchanged. Every
text pair passes AA, and the edges and focus rings pass 3:1. The Console links the file before `style.css`. The
phone listener serves exactly two files from `static/` (`tokens.css` and the dark logo) through a small allow-listed
route in `basir/api/ingest.py`. Every other `static/` path still answers 404 there.

### Phone page (`basir/api/phone/`)

- **Bottom bar**: equal grid columns, each an icon above a short word. The icons are inline SVG, hidden from screen
  readers, and the words stay in `data-i18n` spans. Stop is red with a stop square. All four buttons fit at 360 px in
  both languages, at 68 px tall.
- **Toggles** draw a switch after their words (knob and track, mirrored in Arabic). The chosen language is a solid
  accent fill with dark text. The words still say on and off, and `aria-pressed` is unchanged.
- **Focus**: a yellow 3 px ring (`--focus`) on every control. It shows over the camera.
- **Translated accessible names**: a new `data-i18n-label` and `data-i18n-alt` in `applyLang()` set `aria-label` and
  `alt` from `strings.js`. The bubble, the directions region, the walk card, the walk picker, the language group, the
  name and relation fields and both sighting pictures now follow the language. Two new strings, each in English and
  Arabic: `bubble-label` and `seen-where`.
- **Reduced motion**: no glow, spin, transitions or orb bounce, and `orb.js` slows the liquid to a quarter.
  `prefers-contrast: more` makes the scrims solid black and the muted text full strength.
- **Type in rem** throughout, so the phone's font size setting applies. Answers are 1.25 rem and semi-bold; the
  question heard is italic, to set it apart.
- **Sheets**: a grab handle, and a title row with Close that stays at the top while the sheet scrolls. Section
  headings are clear small caps with a divider. The front-camera checkbox is now a full-width 56 px row with a
  28 px box. People rows and their buttons are at least 48 px.
- **Pairing and ready screens**: the Basir logo next to the name. The pairing code sits in a dashed frame. Start is
  68 px tall.
- The back arrow sits higher, clear of the state line.

### Console (`basir/api/static/style.css`, templates)

- One button style (36 px, `--border-strong` edge, hover, primary in accent with `--on-accent` text). Form fields are
  styled in both themes. Segmented controls mark the choice with a fill, bold text and an underline bar.
- `:focus-visible` gives one ring everywhere. A **Skip to content** link comes first. The sidebar is a
  `<nav aria-label="Console tabs">`, its icons are `aria-hidden`, and the current tab has an accent bar.
- Status chips in the top bar: each a pill. A down service shows an orange dot, and screen readers hear "up" or
  "down" (`sr-only` text in `partials/status.html`). The bar is a `role="status"` region.
- The Ask and Conversations tabs use the tokens for their chips, messages and errors. The question bubble uses
  `--on-accent`.
- Cards, tables, panels and iframes share the radii and a soft shadow. Table headers have a tinted row.
  `prefers-reduced-motion` and `forced-colors` are handled.
- The manual pairing field got an `aria-label`.

### Tests

`tests/test_ui_polish.py` checks five things:
- both UIs load the same tokens;
- no web fonts or URLs in the stylesheets;
- the phone listener serves only the two shared assets;
- every translated label key exists in both languages;
- the bottom bar keeps its ids and `data-i18n` words.

## Before and after

Each picture has the old version on the left and the new one on the right.

### Phone

| State | Before / after |
| --- | --- |
| Pairing | [phone_412_en_pairing](50-ui-review/phone_412_en_pairing.png) |
| Ready | [phone_412_en_ready](50-ui-review/phone_412_en_ready.png) |
| Streaming | [phone_412_en_streaming](50-ui-review/phone_412_en_streaming.png) |
| An answer | [phone_412_en_answer](50-ui-review/phone_412_en_answer.png) |
| Guiding (left arrow lit) | [phone_412_en_guiding](50-ui-review/phone_412_en_guiding.png) |
| Settings, top / bottom | [phone_412_en_settings](50-ui-review/phone_412_en_settings.png), [phone_412_en_settings_end](50-ui-review/phone_412_en_settings_end.png) |
| People sheet | [phone_412_en_people](50-ui-review/phone_412_en_people.png) |
| Keyboard focus | [phone_412_en_focus](50-ui-review/phone_412_en_focus.png) |
| Arabic: ready, answer, settings | [phone_412_ar_ready](50-ui-review/phone_412_ar_ready.png), [phone_412_ar_answer](50-ui-review/phone_412_ar_answer.png), [phone_412_ar_settings](50-ui-review/phone_412_ar_settings.png) |
| 360 px: streaming (EN, AR), Arabic settings | [phone_360_en_streaming](50-ui-review/phone_360_en_streaming.png), [phone_360_ar_streaming](50-ui-review/phone_360_ar_streaming.png), [phone_360_ar_settings](50-ui-review/phone_360_ar_settings.png) |

![Streaming at 360 px in Arabic: Stop was cut off, now all four buttons fit](50-ui-review/phone_360_ar_streaming.png)

![Settings: switches, a large checkbox row, a title that stays](50-ui-review/phone_412_en_settings_end.png)

### Console

| Tab | Light | Dark |
| --- | --- | --- |
| Live | [light](50-ui-review/console_live_light.png) | [dark](50-ui-review/console_live_dark.png) |
| Devices | [light](50-ui-review/console_devices_light.png) | [dark](50-ui-review/console_devices_dark.png) |
| Ask | [light](50-ui-review/console_ask_light.png) | [dark](50-ui-review/console_ask_dark.png) |
| Conversations | [light](50-ui-review/console_conversations_light.png) | [dark](50-ui-review/console_conversations_dark.png) |
| Guide me | [light](50-ui-review/console_guide_light.png) | [dark](50-ui-review/console_guide_dark.png) |
| Objects, People | | [objects](50-ui-review/console_objects_dark.png), [people (light)](50-ui-review/console_people_light.png) |
| 3D map, Experiments, Dashboards | | [map](50-ui-review/console_map_dark.png), [experiments](50-ui-review/console_experiments_dark.png), [dashboards](50-ui-review/console_dashboards_dark.png) |
| Pipelines, Robot (planned) | [pipelines](50-ui-review/console_pipelines_light.png), [robot](50-ui-review/console_robot_light.png) | |
| Keyboard focus | [light](50-ui-review/console_focus_light.png) | [dark](50-ui-review/console_focus_dark.png) |
| Narrow (800 px) | | [dark](50-ui-review/console_narrow_dark.png) |

![Devices in dark mode: the approve request, steps and table](50-ui-review/console_devices_dark.png)

## Still open

- **TalkBack on the realme.** The live regions need a listen on the real phone. The overlay announces the state
  line, the answer and the status line (all `aria-live`) while Basir also speaks the answer aloud. With spoken
  answers on, a TalkBack user may hear the answer twice. It was left as it is: the fix (say the answer only once)
  needs a real TalkBack test, and the right choice may depend on whether spoken answers are on.
- **Chrome's text scaling on the phone** (Settings → Accessibility → Text scaling). Sizes are rem now, but how they
  look at 150–200 % is unchecked. The bottom bar wraps its words, but the stage could get crowded.
- **AR mode**: the DOM overlay was not seen in WebXR. The styles are the same, but check that the sheets and the
  bottom bar look right over the AR camera.
- The Console's segmented controls show their choice by style. They have no `aria-pressed`, which would need small
  changes in `live.js`, `map.js` and the page scripts.
- Vendoring htmx and the QR generator, so the Console works offline.
