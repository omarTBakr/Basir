# 53. Why the live map is a mess, measured

2026-12-14. The realme's 3D map was a cluttered mess (1.18 M points, several copies of each wall). The plan was to
clean it with cheaper filters: sharper depth edges, a shorter range, and points kept only where two keyframes agree.
Before changing the live map, `scripts/replay_map.py` measured whether that would help.

## The measurement

`scripts/replay_map.py <recording>` rebuilds a colour-only recording's map offline the way the Console fuses it:
- the poses the phone's tracker produced (`estimated.txt`);
- each keyframe's estimated depth (Depth Anything V2, cached in `outputs/depth_cache/`), with the phone's saved depth
  scale;
- 2 cm voxels.

It scores each map with:
- **violations:** the share of points floating in space another keyframe saw as empty. Every 5th keyframe checks the
  map; a point that projects more than 10 % (+5 cm) in front of the depth measured there is clutter.
- **seen twice:** the share of points whose 5 cm cell at least 2 keyframes saw.

On recording `phone_phone-uomc_20261214-214701` (494 frames, 3 tracking segments):

| Setting | Points | Violations | Seen twice |
| --- | ---: | ---: | ---: |
| Live today (edges 4 %, 3.5 m, every hit) | 1,047,007 | 51.3 % | 72.0 % |
| Edges 2 %, 3 m | 941,094 | 53.0 % | 73.8 % |
| Edges 2 %, 3 m, 5 cm cell seen twice | 677,098 | 56.1 % | 100 % |
| Edges 2 %, 3 m, 8 cm cell seen twice | 799,505 | 54.9 % | 84.7 % |
| 2 cm voxel seen by 2 keyframes | 270,242 | 60.8 % | 99.5 % |

![Top-down, live today and filtered](53-live-map-clutter/top_down.jpg)

## What it says

**Half of the map contradicts itself, and filtering does not change that.** The filters remove points, but the
remaining ones are as often in the wrong place, or more often. The top-down views show the same thing: several offset
copies of each wall, with or without filters. The clutter does not come from flying pixels or noisy depth. It comes
from keyframes placed wrong:
- the tracker restarted 10 times in 4 minutes, and each restart was chained by a gyroscope turn only;
- the merges corrected anchors by 0.24–0.55 m;
- each frame's monocular depth has its own scale error, about 15 % ([32](32-colour-only.md)).

So the live map keeps its filters as they are. The fix is to place the keyframes better: a learned multi-view model
that estimates poses and depth together, over the whole walk, after it ends (the map rebuild, next). That rebuild is
judged with the same script and numbers: the violation rate must drop well below 51 %.
