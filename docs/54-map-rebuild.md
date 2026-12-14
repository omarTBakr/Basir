# 54. The after-walk map rebuild

2026-12-15. The live map of a colour-only phone is a smear: [53](53-live-map-clutter.md) measured that 51 % of the
realme walk's points float in space another view saw as empty. The cause is how the keyframes were placed, not noise:
- the tracker restarted 10 times in 4 minutes;
- each restart was chained by a gyroscope turn only;
- every frame's depth had its own scale error.

Filters cannot fix that. A model that looks at many frames together and places them consistently can. This runs one
after the walk, on the recording, and saves a clean map.

## Which model: VGGT, measured against MASt3R-SLAM

Both were run on recording `phone_phone-uomc_20261214-214701`:
- 494 frames over 4.4 minutes, about 1.9 frames a second;
- 469 of them posed by the phone's tracker;
- the laptop's RTX 4060 (8 GB), with Gemma and the Basir worker stopped and the speech model still loaded.

Each map is scored with `free_space_violations`, the measure from [53](53-live-map-clutter.md): the share of points
that some view (every 5th) saw as empty space.

| | Live map | **VGGT-1B** | MASt3R-SLAM |
| --- | ---: | ---: | ---: |
| Walk mapped | all | all 469 frames | ~40 %: lost from frame 129 to 360 |
| Points violating free space | 51 % | **9.5 %** | 0.5 % (10 keyframes only) |
| Points seen from 2+ places (5 cm) | 72 % | 97 % | 53 % |
| Gravity spread (deg; 0 = no tilt drift) | 8.9 | 12.1 | 10.2 |
| Time | live | 7 min | 2 min 40 s |
| Peak GPU | — | 5.4 GB | ~6.4 GB (7.8 of 8.2 GB in use) |

![Top-down: the live map and VGGT's](54-map-rebuild/top_down.jpg)

**MASt3R-SLAM failed on this walk.** It tracks each frame from the one before and is built for 15–30 fps video. At
1.9 frames a second it lost its place after a minute and found it again only near the end. Its low violation number
comes from mapping a small part of the room. It was built in a CUDA 12.4 container: this laptop's GCC 16 is too new
for its CUDA 12.8. It is not part of Basir.

**VGGT** (Meta, CVPR 2025) looks at a batch of frames at once and returns each one's pose, intrinsics and depth, so
sparse frames do not hurt it. The map has straight walls and one copy of each.

Its weak spots:
- **Scale drift between chunks.** Chunk joins vary in scale from 0.77 to 1.88.
- **More tilt drift than the tracker.** Gravity spread is 12° against the tracker's 8.9°.

The map is stood upright from the mean gravity, so the tilt matters less than the number suggests.

## How it runs

[map_rebuild.png](../software_engineering/3_sequence_diagrams/map_rebuild.png) shows the flow, and
[map_rebuild classes](../software_engineering/4_class_diagrams/map_rebuild.png) the classes.

1. **Pipelines tab → "Rebuild the newest walk's map".** The button is refused while a phone is connected. Meanwhile
   new phones are closed with "the map is being rebuilt: try again in a few minutes" (1013).
2. **GPU hand-over** (`basir.rebuild.handover.GpuHandover`):
   - stop the Gemma container (`REBUILD_PAUSE_CONTAINER`, default `basir-llm-1`), if it is running;
   - stop the worker;
   - run `scripts/run_pipeline.py map_rebuild`, with its output in `outputs/rebuild/last.log`;
   - start the worker and Gemma again, even when the rebuild fails.
3. **The walk** (`basir.rebuild.walk`):
   - **frames:** the ones the tracker posed;
   - **reference depth:** the phone's own, or Depth Anything V2 (cached) times the phone's calibrated scale;
   - **model:** VGGT on chunks of 24 frames, 8 shared with the previous chunk;
   - **join:** each chunk is moved onto the walk so far by a similarity fitted on the shared frames' confident depth
     points (`join_chunks`);
   - **metres:** the median depth ratio to the reference;
   - **upright:** mean gravity to +Y, from each frame's up reading;
   - **fused:** like the live map (2 cm voxels, depth edges and the least sure 30 % of each depth map dropped);
   - **scored:** violations, plus `segment_offsets`: how far each live tracking segment's path still is from the
     rebuilt one after the best fit (its bend, not its shift).
4. **MLflow** (experiment `map-rebuild`):
   - the parent run holds `cloud.ply`, `poses.txt` and `report.json`, with the tag `basir.up = 0,1,0`;
   - the steps `check_env`, `rebuild` and `gate` are child runs;
   - the gate fails above 25 % violations.
5. **3D map tab → Saved run → "rebuilt-…"**:
   - the tab lists only parent runs that succeeded;
   - it uses the run's up axis, so the room stands on the grid.

![The rebuilt walk in the 3D map tab](54-map-rebuild/map_tab.jpg)

**Measured from the button** (2026-12-15, the same walk):
- 7.4 minutes, peak 5.4 GB;
- 354,465 points, 11.8 % violations;
- after the best fit, the 3 live tracking segments' paths still differed from the rebuilt ones by 0.06–0.12 m RMS.

Gemma and the worker were back within a minute.

## Setup and licence

- **Code:** VGGT's package pins `numpy<2` (Basir uses 2), so it is not a dependency. `basir.rebuild.vggt.ensure_code`
  clones it once, at a pinned commit, into `~/.cache/basir/rebuild/vggt` (`REBUILD_VGGT_DIR`) and imports it from
  there. `einops` is its only extra package.
- **Weights:** `facebook/VGGT-1B` (5 GB) is downloaded from Hugging Face on first use.
- **Memory:** the backbone runs in bfloat16 and the depth head decodes 2 frames at a time; with the default 8 it does
  not fit next to the speech model.
- **Licence:** VGGT's code and weights are under Meta's VGGT research licence, for non-commercial use. A commercial
  checkpoint exists on request.

## Not done yet

- **The rebuilt poses do not correct the memory.** Remembered objects and directions still use the live poses.
  `poses.txt` and the per-segment offsets are what that change would read.
- **No automatic rebuild after a recording stops.** It starts from the button only.
- **Scale drift between chunks.** One alignment over the whole walk (all chunks at once), or more overlap, would
  reduce it.
