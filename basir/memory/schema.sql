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

-- docs/32: a session relocalised into another world keeps its own poses; this maps them into that world.
ALTER TABLE memory_sessions ADD COLUMN IF NOT EXISTS t_world_session real[];   -- row-major 4x4, NULL = identity

-- docs/33: the background object catalogue. A keyframe is scanned once (catalogued_at), its boxes merged by
-- label and 3D position (same world, within CATALOGUE_MERGE_M) into objects.
ALTER TABLE keyframes ADD COLUMN IF NOT EXISTS catalogued_at timestamptz;
CREATE INDEX IF NOT EXISTS keyframes_uncatalogued ON keyframes (t_wall) WHERE catalogued_at IS NULL;
CREATE TABLE IF NOT EXISTS objects (
    id          uuid PRIMARY KEY,
    world       text NOT NULL,                 -- the keyframe session's world
    label       text NOT NULL,
    xyz         real[],                        -- world point (NULL without a position)
    first_seen  timestamptz NOT NULL,
    last_seen   timestamptz NOT NULL,
    sightings   integer NOT NULL DEFAULT 1,
    keyframe_id uuid REFERENCES keyframes ON DELETE SET NULL,  -- the best view so far
    box         real[] NOT NULL,               -- [x0, y0, x1, y1] in that keyframe, pixels
    score       real NOT NULL,                 -- that view's detection score
    thumb_path  text                           -- mask thumbnail, relative to KEYFRAME_DIR
);
CREATE INDEX IF NOT EXISTS objects_world_label ON objects (world, label);
CREATE INDEX IF NOT EXISTS objects_last_seen ON objects (last_seen DESC);

-- Every place an object was seen, newest kept (docs/33, "Remembered while exploring"). The position is in the
-- session's own coordinates; its world comes from memory_sessions at read time, so a tracking segment that merges
-- back later (t_world_session) still lands in the right place. `stale`: guidance went there and it was gone.
CREATE TABLE IF NOT EXISTS object_sightings (
    id          bigserial PRIMARY KEY,
    session     text NOT NULL,
    device      text NOT NULL,
    label       text NOT NULL,
    xyz         real[] NOT NULL,
    score       real NOT NULL,
    keyframe_id uuid REFERENCES keyframes ON DELETE CASCADE,
    box         real[],
    t_wall      timestamptz NOT NULL,
    source      text NOT NULL DEFAULT 'explore',   -- explore (the scan while streaming) or guidance (found it)
    stale       boolean NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS object_sightings_label ON object_sightings (label, t_wall DESC);

-- docs/41: people you introduced, for one phone session only. `session` is the phone session's root (session_root),
-- so a reconnect within SESSION_END_GRACE_S (a `.c<n>` part of the same root) keeps them. Erased with the session's
-- objects when it ends; unknown faces are never stored.
CREATE TABLE IF NOT EXISTS people (
    id          uuid PRIMARY KEY,
    session     text NOT NULL,
    device      text NOT NULL,
    name        text NOT NULL,
    relation    text NOT NULL DEFAULT '',
    notes       text NOT NULL DEFAULT '',
    created     timestamptz NOT NULL DEFAULT now(),
    last_seen   timestamptz,
    world       text,                          -- where `xyz` is (a world of this session), NULL without a position
    xyz         real[],
    thumb_path  text                           -- face thumbnail, relative to KEYFRAME_DIR
);
CREATE INDEX IF NOT EXISTS people_session ON people (session);
CREATE TABLE IF NOT EXISTS person_faces (
    id          bigserial PRIMARY KEY,
    person_id   uuid NOT NULL REFERENCES people ON DELETE CASCADE,
    embedding   vector(512) NOT NULL,          -- ArcFace, L2-normalised
    t_wall      timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS person_faces_person ON person_faces (person_id);
-- Phone sessions that ended (docs/41): their objects are gone, and re-scanning the catalogue skips their keyframes.
CREATE TABLE IF NOT EXISTS ended_sessions (
    session     text PRIMARY KEY,              -- the root
    ended       timestamptz NOT NULL DEFAULT now()
);
-- docs/48: phone sessions still open, and when their phone was last connected, so a Console restart can keep a
-- session its phone comes back to instead of erasing it.
CREATE TABLE IF NOT EXISTS live_sessions (
    session     text PRIMARY KEY,              -- the root
    device      text NOT NULL,
    part        integer NOT NULL DEFAULT 0,    -- connections so far in the root, minus one (.c<n>)
    last_seen   timestamptz NOT NULL DEFAULT now()
);

-- docs/42: the phone owner's face, learnt once from the front camera so Basir never asks about or announces them.
-- Kept across sessions (one row per phone); the Console's People tab can forget it.
CREATE TABLE IF NOT EXISTS owners (
    device      text PRIMARY KEY,
    created     timestamptz NOT NULL DEFAULT now(),
    thumb_path  text                           -- face thumbnail, relative to KEYFRAME_DIR
);
CREATE TABLE IF NOT EXISTS owner_faces (
    id          bigserial PRIMARY KEY,
    device      text NOT NULL REFERENCES owners ON DELETE CASCADE,
    embedding   vector(512) NOT NULL           -- ArcFace, L2-normalised
);
CREATE INDEX IF NOT EXISTS owner_faces_device ON owner_faces (device);
-- docs/45: what to call the owner (asked once after the face is learnt), kept across sessions like the face
ALTER TABLE owners ADD COLUMN IF NOT EXISTS name text;
ALTER TABLE owners ADD COLUMN IF NOT EXISTS name_asked timestamptz;  -- when Basir last asked it (at most once a day)

-- docs/42: objects the user named after Basir asked (or "what is this?"). They are catalogue objects with the user's
-- name, the phone session root that taught them (erased with it), and how they look (SigLIP 2 crops) so they are
-- recognised again; the catalogue's Clear keeps them.
ALTER TABLE objects ADD COLUMN IF NOT EXISTS taught_session text;
ALTER TABLE objects ADD COLUMN IF NOT EXISTS name text;
CREATE TABLE IF NOT EXISTS object_looks (
    id          bigserial PRIMARY KEY,
    object_id   uuid NOT NULL REFERENCES objects ON DELETE CASCADE,
    embedding   vector(768) NOT NULL,          -- SigLIP 2 image embedding of the crop, L2-normalised
    t_wall      timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS object_looks_object ON object_looks (object_id);
