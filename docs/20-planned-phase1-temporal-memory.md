# Phase 1: L1 temporal memory (find it in a frame)

> **Planned, not built.** This page holds the goal only. It's filled in when the phase lands.

**Goal.** Give Basir its first memory: remember *when* it saw something, and show it. The camera stream is reduced to **keyframes**; each keyframe's **SigLIP 2** image embedding is stored in **pgvector** on the stack's existing Postgres, with its time, pose and depth. A question ("where is the water bottle?") is embedded as text and matched against the keyframes. An open-vocabulary detector (**Grounding DINO**) then looks for the object in the top matches only, and **SAM 2** cuts the object out of the best frame with a box prompt. The answer is that frame with a bounding box and the object's mask, plus "**seen 42 s ago**", in a Console **Ask** tab.

Nothing is detected while recording: objects are found only when asked about, so any phrase works and the GPU does no detection work on frames nobody asks about. Detections are cached per keyframe and phrase, so asking twice is instant. The stored pose and depth let Phase 3 turn the mask into a 3D position without re-recording.

**Status.** The **Ask** loop is built ([Ask](24-ask-voice.md)): voice or text, Arabic or English, Gemma 4 with a `find_object` tool that answers "nothing remembered yet" until the locator below exists. The keyframe memory and the locator are not started. The groundwork is built: frames arrive through the `FrameSource` interface ([Datasets](03-datasets.md#reading-frames)) or the phone WebSocket ([Server and UI](09-server-and-ui.md)), the GPU worker's stub model is the slot the first real model goes into, and Langfuse tracing is wired in and waiting for the first query ([Experiment tracking](06-experiment-tracking.md#langfuse-tracing)).

## Why image embeddings, not Gemma captions (measured 2026-12-06)

Instead of embedding keyframe images, we could ask Gemma 4 to describe each keyframe and embed
the text. We measured that on 8 TUM frames (4 from `fr1_desk`, 4 from `fr1_room`) with Gemma 4
E4B Q4_0 on llama.cpp on the RTX 4060:

| Prompt | Time per frame | Output |
|---|---|---|
| One-sentence caption | 0.60 s (0.37 s with 2 parallel slots) | about 25 tokens at 60 tokens/s |
| Inventory of every object with colour and place | 4.5 s | 130–300 tokens; 5 of 8 hit the 300-token cap |

Each image costs only about 140–185 prompt tokens, so the vision encoder sees a small,
low-detail image. What the captions missed:

- In the room frame, the **small plastic bottle** beside the red letter trays was never named
  ("Object on shelf: white"). That is exactly the kind of "where is my water bottle?" object
  Basir is for. The bear's chair became a "table".
- In the desk frame (motion-blurred), the laptop became a "keyboard", and the small red object
  and the disc were not mentioned.

A caption holds only what the model chose to say. Whatever it leaves out can never be found by
text search. An image embedding keeps the whole frame, and Grounding DINO then looks for the
asked-for object explicitly. Speed points the same way: at 2 keyframes/s per phone, inventory
captions cannot keep up, and they would hold the llama.cpp slots that Ask needs.

**Decision:**
- Keep SigLIP 2 image embeddings as the index.
- Gemma captions can come later (Phase 5) as background enrichment of stored keyframes, when the
  GPU is idle, for keyword and hybrid search ("the mug I had this morning").
- Add a **sharpness check** to the keyframe filter: variance of the Laplacian below a threshold
  tuned on a recorded session means a blurred frame, which is skipped. Blur ruined one of the 8
  sampled frames.
