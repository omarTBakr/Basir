# 46. Answers made for listening; cheaper, faster cloud defaults

2026-12-14. A review of what Basir says found answers written for someone who can see the screen: "the picture is on
the screen", "the arrows on the screen will lead the way", "about 40° to your left". Basir's user may not see the
screen. This page covers those answers, the default Claude model and timeout, and corrections to the docs.

## No screen in spoken answers

The Ask system prompt (`ask-system`, EN and AR, [basir/prompts.py](../basir/prompts.py)) told the model to say that
the picture and the arrows were on the screen. It now says:
- the user may not see the screen: never mention the screen, a picture or arrows;
- after the directions, say that the tones and the vibration will lead the way (the cues of
  [cues.js](../basir/api/phone/cues.js));
- if the object found is not the one described, say that Basir can guide the user to the closest one.

The screen still shows the picture and the arrows for anyone who can see them. Only the spoken answer changed. The new
text is version 2 of `ask-system-en` and `ask-system-ar` in Langfuse (`scripts/langfuse_prompts.py`, [45](45-owner-name-and-versioned-prompts.md)).

## Clock-face directions and steps

`describe()` in [directions.py](../basir/spatial/directions.py) used to give degrees and metres: "about 40° to your
left, about 2.3 m away". Most people find a clock face and a count of steps easier to follow:

| Before | Now |
| --- | --- |
| straight ahead, about 3 m away | straight ahead, at 12 o'clock, about 4 steps away (3 m) |
| about 90° to your right, about 2.0 m away | at 3 o'clock, to your right, about 3 steps away (2.0 m) |
| about 150° to your right | at 5 o'clock, to your right |
| behind you | behind you, at 6 o'clock |

- `clock_hour(bearing)`: 12 is straight ahead, 3 is right, 6 is behind, 9 is left (30° an hour, rounded).
- `steps(distance)`: one step is `STEP_M = 0.7` m, at least one step.
- The metres stay in brackets. `Direction.as_dict()` (the page, the map) also carries `clock` and `steps`.
- The model gets the same text and says it in the question's language. The Arabic prompt's example is "عند الساعة
  اثنين، على بعد ثلاث خطوات".

Live guidance (the tones, the vibration and the arrows) is not changed: it already follows the exact angle
([39](39-exact-heading.md)).

## Claude defaults: Haiku, and a shorter wait

- **Haiku by default.** `ANTHROPIC_MODEL` now defaults to `claude-haiku-5-5` in
  [config.py](../utilities/config.py) and `ClaudeClient`. In the earlier test it answered as accurately as Sonnet,
  for about one eighteenth of the cost per answer. `env/.env` can still pick another model.
- **A slow cloud fails in seconds, not minutes.** Claude calls had the local model's 60 s timeout and 2 retries, so a
  dropped connection could leave the user waiting for three minutes. Claude now has its own settings:
  `ANTHROPIC_TIMEOUT_S` (15 s) and `ANTHROPIC_MAX_RETRIES` (1). The local picture check keeps `LLM_TIMEOUT_S` (60 s).

## What goes to the cloud

[24](24-ask-voice.md) and [claude.py](../basir/ask/claude.py) said that only the question and the `find_object`
results go to Anthropic. That stopped being true when people ([41](41-people-and-session-lifetime.md)) and the owner's
name ([45](45-owner-name-and-versioned-prompts.md)) arrived. The system prompts now hold names, relations and notes,
and the people tools return names. [24, "What goes to the cloud"](24-ask-voice.md#what-goes-to-the-cloud-with-anthropic)
lists what is sent. Pictures, faces, audio, positions and maps never are.

## Stale docs fixed

- The README quickstart started `scripts/worker.py`, which was removed when the pipelines moved to Airflow.
  Airflow runs the tasks itself.
- The project tree in [12](12-architecture.md) was missing seven packages (estimate, memory, query, guidance,
  people, teach and bench), the Claude client, the prompt registry and five Console tabs.
- [docs/README](README.md) linked the UML to an old branch. It now links to
  [software_engineering/](../software_engineering/README.md) in the repository.

## Tests

- `test_spatial_locate.py`: bearings to clock hours (0°, ±15°, 150°, ±180°, −90°), distances to steps, and
  `as_dict()` carrying both.
- `test_prompts.py`: the EN and AR system prompts never send the user to the screen, and they ask for a clock face.
- `test_ask_claude.py`: Haiku by default, a 15 s timeout and 1 retry for Claude, 60 s kept for the local model.
