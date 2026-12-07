-- Basir's keyframe memory (Phase 1). Applied at Console start; every statement is idempotent.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS keyframes (
    id          uuid PRIMARY KEY,
    device      text NOT NULL,
    session     text NOT NULL,
    t_wall      timestamptz NOT NULL,          -- server receipt time: "seen N minutes ago"
    t_sensor    double precision,              -- the phone's own clock
    jpeg_path   text NOT NULL,                 -- relative to KEYFRAME_DIR
    depth_path  text,                          -- 16-bit PNG, mm (AR only; Phase 3)
    pose        real[],                        -- T_world_cam, row-major 4x4 (AR only)
    intrinsics  jsonb,
    width       integer NOT NULL,
    height      integer NOT NULL,
    embedding   vector(768) NOT NULL           -- SigLIP 2 image embedding, L2-normalised
);
CREATE INDEX IF NOT EXISTS keyframes_embedding ON keyframes USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS keyframes_session_time ON keyframes (session, t_wall);
CREATE INDEX IF NOT EXISTS keyframes_time ON keyframes (t_wall);

-- Grounding DINO results per (keyframe, phrase, model): asking twice is instant. [] = looked, not there.
CREATE TABLE IF NOT EXISTS detections (
    keyframe_id uuid NOT NULL REFERENCES keyframes ON DELETE CASCADE,
    phrase      text NOT NULL,
    model       text NOT NULL,
    boxes       jsonb NOT NULL,                -- [{"box": [x0, y0, x1, y1], "score": s}, ...] in pixels
    PRIMARY KEY (keyframe_id, phrase, model)
);

-- Phase 3: the world each session's poses are in. Positions are only compared, grouped or turned into
-- directions within one world. A phone (WebXR) session is its own world (its origin is where AR started);
-- TUM sequences of one motion-capture room share one ("tum-freiburg1"). The AprilTag home frame will
-- later map worlds into one home.
CREATE TABLE IF NOT EXISTS memory_sessions (
    session     text PRIMARY KEY,
    device      text NOT NULL,
    world       text NOT NULL,
    world_up    real[] NOT NULL,               -- gravity "up" in that world: [0,1,0] WebXR, [0,0,1] TUM
    created     timestamptz NOT NULL DEFAULT now()
);
