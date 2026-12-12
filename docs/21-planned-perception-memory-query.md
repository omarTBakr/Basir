# Planned: perception, spatial memory, query and guidance

> **Planned, not built.** This page holds the goals only. Each section is filled in when its feature lands.

No model is trained from scratch: detection, segmentation, embeddings and depth come from pretrained models (Grounding DINO / YOLO-World, SAM 2/3, SigLIP 2, Depth Anything). The new work is the memory, the query-time search and the guidance.

## Small objects and speed

**Goal.** Only what the keyframe memory evaluation asks for. A whole-frame embedding can rank a frame holding a small object (keys, a remote) too low to reach the frames the detector looks at. Fixes, in order: search more frames, add embeddings of image tiles, and detect common household objects while recording if query-time detection is too slow.

**Status.** Planned.

## L2 spatial memory

**Goal.** Know *where* the object is: back-project the keyframe memory mask with the keyframe's stored depth and pose into a 3D position, group sightings that fall within half a metre as one object, and give directions as a bearing and distance from where you stand ("turn right ~120°, go about 2.3 m").

**Status.** Planned. It builds directly on the geometry check geometry ([Geometry](02-geometry.md), [Replay and point clouds](05-replay-and-pointcloud.md)).

## Re-acquisition and segmentation

**Goal.** Live guidance that updates as you move, a "Found it!" mask once the object is back in view, tracking, and handling of objects that have moved.

**Status.** Planned.

## Smart querying

**Goal.** Understand free-form questions: LLM query parsing, hybrid retrieval and VLM reranking.

**Status.** Planned.
