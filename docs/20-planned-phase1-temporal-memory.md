# Phase 1: L1 temporal memory (find it in a frame)

> **Planned, not built.** This page holds the goal only. It's filled in when the phase lands.

**Goal.** Give Basir its first memory: remember *when* it saw something, and show it. The camera stream is reduced to **keyframes**; each keyframe's **SigLIP 2** image embedding is stored in **pgvector** on the stack's existing Postgres, with its time, pose and depth. A question ("where is the water bottle?") is embedded as text and matched against the keyframes. An open-vocabulary detector (**Grounding DINO**) then looks for the object in the top matches only, and **SAM 2** cuts the object out of the best frame with a box prompt. The answer is that frame with a bounding box and the object's mask, plus "**seen 42 s ago**", in a Console **Ask** tab.

Nothing is detected while recording: objects are found only when asked about, so any phrase works and the GPU does no detection work on frames nobody asks about. Detections are cached per keyframe and phrase, so asking twice is instant. The stored pose and depth let Phase 3 turn the mask into a 3D position without re-recording.

**Status.** The **Ask** loop is built ([Ask](24-ask-voice.md)): voice or text, Arabic or English, Gemma 4 with a `find_object` tool that answers "nothing remembered yet" until the locator below exists. The keyframe memory and the locator are not started. The groundwork is built: frames arrive through the `FrameSource` interface ([Datasets](03-datasets.md#reading-frames)) or the phone WebSocket ([Server and UI](09-server-and-ui.md)), the GPU worker's stub model is the slot the first real model goes into, and Langfuse tracing is wired in and waiting for the first query ([Experiment tracking](06-experiment-tracking.md#langfuse-tracing)).
