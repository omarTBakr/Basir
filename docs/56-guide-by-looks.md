# 56 Guidance that recognises the object by its looks

2026-12-15. Two changes to guiding someone to an object they asked about.

- **The picture.** The phone used to show the whole keyframe where the object was seen, with its mask and box
  drawn, all through guidance. It now shows the object zoomed in, and the whole keyframe one tap away. When guidance
  finds the object, the card goes away and only the live outline on the camera shows it.
- **The check.** Guidance re-found the object by its name only: Grounding DINO boxes, a SAM 2 mask, and a 3D check
  that the mask's point lies within 0.5 m of the remembered place ([29](29-guidance.md)). On a colour-only phone the
  pose is the weak part ([55](55-faster-tracking.md)): with the pose off, the right object in plain view was
  "missing". Now each candidate box is also compared with the stored picture of the object.

## The zoomed picture

`GET /memory/sighting.jpg?…&c=1` crops the signed sighting picture to the object's box plus 40 % of its size on
every side, at least 256 px wide and tall, kept inside the frame (`zoom_crop` in `basir/memory/models.py`). The
crop parameter is not signed: it shows less of a picture the link already allows. The Ask session's `sighting`
event sends `image` (the crop) and `image_full` (the whole keyframe); tapping the card on the phone enlarges it
and switches to the whole keyframe.

## Found by its looks

`Reacquirer` (`basir/guidance/reacquire.py`) gets a `looks` source from the app: the target's box in its stored
keyframe, with 10 % around it, embedded once per target with SigLIP 2 (`embed_images`, the model the memory
already uses). Guidance targets now carry their sighting's box.

- **`check`** (the pose says the object should be in view): the 3 boxes nearest the projected point are embedded
  too. A box within 0.5 m of the remembered place is found as before, whatever it looks like. Otherwise, a box whose
  cosine with the stored picture is at least `GUIDANCE_LOOKS_MIN` (0.85) is found *by its looks*, wherever the pose
  puts it. As with every find, two agreeing checks confirm it and guidance then follows the live 3D point.
- **`scan`** (the pose is rough, bridged by the gyroscope, or says the object is out of view): the 3 most confident
  boxes are compared, and one that looks like the stored object is found. If the detector sees nothing, the frame's
  four quarters are compared instead, and a matching quarter is reported as "seen" there. Two such sightings
  re-anchor the target, as whole-frame sightings already did.
- Every check logs its kind and the best similarity ("Guide check 'mug': found by its looks, looks 0.912").

### The threshold

There are no labelled pairs of two look-alike objects yet, so the threshold was chosen on the TUM objects of the
guidance evaluation (`eval/phase4/masks.yaml`): 10 objects, each labelled in two frames from different places.
SigLIP 2 cosine between the two crops of each object, against crops of different objects:

| | Min | Median | Max |
| --- | ---: | ---: | ---: |
| Same object, another view (10 pairs) | 0.843 | 0.898 | 0.936 |
| Different objects (180 pairs) | — | 0.647 | 0.764 |

| `GUIDANCE_LOOKS_MIN` | Same object found | Different objects above it |
| ---: | ---: | ---: |
| 0.75 | 100 % | 1.1 % |
| 0.80 | 100 % | 0 % |
| **0.85** | 90 % | 0 % |
| 0.90 | 50 % | 0 % |

0.85 keeps a margin above the closest pair of different objects (0.764). Boxes are already the detector's boxes for
the asked phrase, so the danger is a second object of the same kind (two mugs); those can look more alike than these
pairs, which is why the 3D check still wins when it agrees and why a looks-only find also needs two agreeing checks.
Random boxes of the same frames reached 0.91 when they happened to cover part of a labelled object. The quarters
fallback therefore only says "seen" (a direction), never "found".

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `GUIDANCE_LOOKS_MIN` | `0.85` | A live box counts as the object when its SigLIP 2 cosine with the stored picture reaches this, wherever the pose puts it |

## Not measured yet

- **The live effect.** On TUM the pose is the ground truth, so the 3D check already finds every object there.
  The gain is for colour-only phones, which needs a realme walk: ask for an object, walk to it, and read the
  "Guide check" lines for found by its looks.
- **Two objects of the same kind.** No labelled pair yet. If a look-alike is found, raise the threshold.

**Update (docs/58).** On the realme the threshold never fired: live boxes scored 0.72–0.85, and four matches at
0.88–0.93 were dropped because their frames had no depth. The unsure band now goes to Claude, and a looks match
without depth is placed along the camera ray.
