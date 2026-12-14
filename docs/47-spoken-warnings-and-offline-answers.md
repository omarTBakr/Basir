# 47. The phone says its problems; Basir answers without the internet

2026-12-14. Two kinds of failure reached the user only as text on the screen, or as silence:
- the phone losing the laptop, a low battery, or the phone running hot showed only on the screen;
- with the chat on Claude, a lost internet connection left a question unanswered.

Basir's user may not see the screen, so both are now heard and felt.

## Spoken and felt warnings on the phone

[phone.js](../basir/api/phone/phone.js) (`warnAloud`) says each problem with the phone's own voice
(`speechSynthesis`, which works with the laptop gone) and vibrates a pattern of its own:

| When | Said (EN) | Vibration (ms) |
| --- | --- | --- |
| The connection to the laptop drops | "I lost the laptop. I will keep trying." | 300 · 100 · 300 |
| It comes back | "Connected to the laptop again." | 60 |
| Still lost after 3 minutes (the stream stops) | "I lost the laptop for three minutes. Check the Wi-Fi, then tap Try again." | 300 · 100 · 300 · 100 · 600 |
| Battery below 20 % and not charging | "The battery is low, 18 percent. Please plug the phone in." | 200 · 100 · 200 · 100 · 200 |
| The phone runs hot (CPU pressure serious or critical) | "The phone is hot, so I am slowing down." | 500 |

- Each warning is said once, when its state changes, not again while the state lasts.
- A warning never talks over Basir. While Ask is hearing, thinking or speaking (the new `basir-ask-state` event
  from [ask.js](../basir/api/phone/ask.js)), it vibrates at once and is said when Ask is idle again.
- Muting Basir mutes these too. Only the vibration stays.
- Every warning is worded in English and Arabic, in the page's language.

## Answers without the internet

With `LLM_PROVIDER=anthropic`, `make_llm` now returns a `FallbackClient`
([fallback.py](../basir/ask/fallback.py)): Claude first, then the local Gemma, which is already running for the picture
check ([45](45-owner-name-and-versioned-prompts.md)).

- If Claude fails before it has said anything, the same round goes to Gemma. Failures include no connection, a
  timeout (15 s, [46](46-spoken-answers-and-cloud-defaults.md)), an error from the API, or a used-up key.
- A round that failed half-way is not repeated, because the user already heard part of it.
- Each answer's trace records `answered_by`: the Claude model or `gemma-4-e4b`. The log says when Basir fell back.
- If both fail, Basir says so instead of going silent: "Sorry, I can't answer right now: I can't reach the internet
  or my local model." (`NO_LLM`, EN and AR). The Console still gets the error line.
- `LLM_FALLBACK_LOCAL=false` turns the fallback off, for an eval of Claude alone.

## Tests

- `test_ask_fallback.py`:
  - Claude answers when it can.
  - Gemma answers when Claude fails first.
  - A half-said round is not repeated.
  - Both down raise `LLMError`.
  - `make_llm` builds the pair, unless the setting turns it off.
- `test_ask.py`: with no LLM, the user hears `NO_LLM` in their language and the turn ends cleanly.
- `test_phone_warnings.py`:
  - Every warning is in EN and AR, with a vibration pattern of its own.
  - Each warning is raised where its problem is seen.
  - A warning waits for Basir to finish speaking, and respects mute.
