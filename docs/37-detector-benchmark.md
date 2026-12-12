# 37 Detector benchmark

Which open-vocabulary detector should replace Grounding DINO tiny? Measured on 2026-12-09 on the RTX 4060 laptop with
Gemma and the speech service loaded, the Console stopped. **Outcome (the user's choice): the catalogue scan uses OWLv2
base; questions and guidance keep Grounding DINO tiny** (see "The switch" below).

## Two jobs

- **Scan**: the catalogue asks all 80 nouns (plus 10 absent words) on each keyframe while a phone streams.
- **Question**: a where-question asks one word per call. Every labelled and absent word is asked on each frame.

## Ground truth

`eval/detectors/`:
- 100 frames, the sharpest of evenly spaced stretches: 30 TUM fr1/desk, 30 TUM fr1/room, 40 from the realme walk
  `phone_phone-uomc_20261209-062853` (`scripts/bench_detectors.py frames`).
- `boxes_draft.yaml`: boxes that two of five models agree on (IoU ≥ 0.5) (`draft`).
- `corrections.yaml`: every frame checked by eye on the numbered overlays (`sheet`): drop, relabel, add. About 95 % of
  the frames needed a fix. Conventions are in the file's comments (a laptop's keyboard is not a keyboard, cardboard
  boxes are not cereal boxes, a whiteboard is not a window).
- `boxes.yaml` (`fix`): 579 boxes over 24 of the 25 words; 10 absent words (bicycle, umbrella, oven, toothbrush,
  sofa, piano, guitar, horse, surfboard, microwave). "kettle" was swapped for "piano" when a kettle showed up.

## Method

- Same per-word NMS (IoU 0.5) and score floor 0.05 for every model, bf16 where the model supports it; the Grounding
  DINO family at the app's 480 px and at its own default 800 px.
- A box matches a labelled box of the same word at IoU ≥ 0.5 (greedy by score); a box for an absent word is a false
  alarm; boxes for other words are ignored (they may be unlabelled objects).
- **AP50** ranks the models (no cut-off). Also: best F1, recall within a false-alarm budget (0.5 per frame for the
  scan, 0.02 per question asked), absent-word alarms, ms per frame, CUDA peak.
- `uv run --group bench python scripts/bench_detectors.py run`, then `report --mlflow` (experiment
  `bench-detectors`); outputs in `reports/bench_detectors/` (results.md, summary.json, curves).
- Models that read any number of words at once run the whole list in one pass; the Grounding DINO family is limited
  to 256 text tokens, so it runs the 90 words in chunks of 16.

## Results

### Scan (80 nouns per frame)

| Model | ms / frame | AP50 all · TUM · phone | Best F1 | Absent alarms | CUDA peak MB | Licence |
|---|---|---|---|---|---|---|
| omdet-turbo | 69 | **0.63** · 0.64 · 0.60 | 0.61 | 5 | 664 | Apache-2.0 |
| owlv2-base | 73 | **0.60** · 0.58 · 0.69 | 0.62 | 0 | 396 | Apache-2.0 |
| yolo-world-v2-s | 8 | **0.58** · 0.55 · 0.67 | 0.62 | 1 | 141 | AGPL-3.0 |
| yoloe-11m | 17 | **0.54** · 0.53 · 0.61 | 0.64 | 0 | 364 | AGPL-3.0 |
| yoloe-11s | 8 | **0.49** · 0.50 · 0.52 | 0.58 | 3 | 193 | AGPL-3.0 |
| yolo-world-v2-m | 16 | **0.46** · 0.47 · 0.43 | 0.54 | 0 | 273 | AGPL-3.0 |
| llmdet-tiny | 458 | **0.38** · 0.40 · 0.33 | 0.44 | 4 | 545 | Apache-2.0 |
| llmdet-tiny 800 px | 1003 | **0.38** · 0.40 · 0.31 | 0.44 | 3 | 908 | Apache-2.0 |
| mm-grounding-dino-tiny 800 px | 1025 | **0.32** · 0.35 · 0.23 | 0.39 | 0 | 908 | Apache-2.0 |
| mm-grounding-dino-tiny | 475 | **0.31** · 0.33 · 0.22 | 0.40 | 0 | 545 | Apache-2.0 |
| grounding-dino-tiny 800 px | 1022 | **0.24** · 0.24 · 0.22 | 0.33 | 0 | 907 | Apache-2.0 |
| grounding-dino-tiny (**current**) | 470 | **0.23** · 0.24 · 0.21 | 0.32 | 0 | 543 | Apache-2.0 |

### Question (one word per call)

| Model | ms / frame | AP50 all · TUM · phone | Best F1 | Absent alarms | CUDA peak MB | Licence |
|---|---|---|---|---|---|---|
| owlv2-base | 64 | **0.66** · 0.65 · 0.71 | 0.62 | 0 | 396 | Apache-2.0 |
| grounding-dino-tiny (**current**) | 68 | **0.53** · 0.65 · 0.40 | 0.55 | 9 | 543 | Apache-2.0 |
| omdet-turbo | 52 | **0.50** · 0.53 · 0.48 | 0.49 | 10 | 664 | Apache-2.0 |
| grounding-dino-tiny 800 px | 162 | **0.49** · 0.64 · 0.39 | 0.52 | 12 | 907 | Apache-2.0 |
| grounding-dino-base | 82 | **0.49** · 0.54 · 0.48 | 0.53 | 10 | 654 | Apache-2.0 |
| llmdet-tiny | 71 | **0.38** · 0.44 · 0.27 | 0.44 | 3 | 545 | Apache-2.0 |
| mm-grounding-dino-tiny | 68 | **0.28** · 0.34 · 0.13 | 0.38 | 0 | 545 | Apache-2.0 |
| florence-2-base | 69 | no scores | 0.19 | 987 | 620 | MIT |

YOLO-World and YOLOE are scan-only (a fixed class list per call); Florence-2 and Grounding DINO base were run on the
question job only.

## Findings

- **OWLv2 base is best for questions** (AP50 0.66 against 0.53, 0.71 against 0.40 on the realme frames), with no
  absent-word alarms, at the same speed, and is within 3 points of the best scan model: **one model for both jobs**.
- **OmDet-Turbo is the best scan** overall (0.63), but weaker on questions and raised more absent-word alarms.
- Every top scan model is about 2.5× as accurate as the current scan and 6–60× faster, so every keyframe could be
  scanned instead of one every 2 s.
- YOLO-World v2 S is as good as OWLv2 on the phone frames and 9× faster, but AGPL-3.0 would cover Basir if it is
  ever distributed; kept in the optional `bench` group only.
- MM-Grounding-DINO and LLMDet score below their papers here, and the 800 px input does not change that: input size
  is not the cause.
- Florence-2 has no scores, so it cannot say "not there" (987 absent-word boxes): out.
- Caveats: 100 frames, one person's labels, 24 words; one frame's boxes per word are few for rare words (fan, trash
  can). The labels draft came from five of the candidates, which can favour them slightly; every frame was then
  corrected by eye.

## The switch

The user first chose OWLv2 for everything. The end-to-end question test (`scripts/eval_query.py
eval/phase5/tum_queries.yaml`, 14 described questions on TUM, Gemma parsing and picture check) then gave:

| Detector for questions | Cut-off | hybrid | e2e |
|---|---|---|---|
| Grounding DINO tiny | 0.35 | 93 % | 93 % |
| OWLv2 base | 0.2 | 64 % | 57 % |
| OWLv2 base | 0.3 | 64 % | 71 % |

The instance labels of that set are Grounding DINO's own boxes, so two OWLv2 answers (the light blue book, at the
edge of a frame Grounding DINO never boxed it on) were right but scored "unlabelled": about 79 % in truth. The other
misses are real: the wrong book for "thick" and "dark blue", the office chair for "with the teddy bear" and "next to
the window", the white book itself for "next to the white book". Smart querying's description ranking (weights, the picture
check's margin) was tuned with Grounding DINO's boxes and scores, and 14 questions are too few to re-tune it
without overfitting. `eval_query.py` now saves a picture of every miss (`reports/eval_query/<set>/misses/`).

So the user chose a split: OWLv2 base for the catalogue scan (`detect_nouns`, `CATALOGUE_MIN_SCORE` 0.25 picked on
these labels: the same wrong-box rate as Grounding DINO at 0.35 with 2.4× the objects), Grounding DINO tiny for
questions and guidance (`detect`, unchanged). Both stay resident: the worker's peak goes from 1.64 to 1.88 GB.
