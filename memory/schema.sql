-- DriveSense memory store (PostgreSQL 16+ with pgvector)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS drivers (
    id          text PRIMARY KEY,
    name        text
);

CREATE TABLE IF NOT EXISTS trips (
    id           text PRIMARY KEY,
    user_id      text NOT NULL REFERENCES drivers(id) ON DELETE CASCADE,
    start_ts     timestamptz NOT NULL,
    purpose      text,
    time_of_day  text,
    outside_temp real,
    passengers   int
);

-- raw evidence: VSS signal changes and chat turns
CREATE TABLE IF NOT EXISTS signal_events (
    id       text PRIMARY KEY,
    trip_id  text NOT NULL REFERENCES trips(id) ON DELETE CASCADE,
    user_id  text NOT NULL REFERENCES drivers(id) ON DELETE CASCADE,
    ts       timestamptz NOT NULL,
    path     text NOT NULL,
    value    jsonb,
    zone     text
);
CREATE INDEX IF NOT EXISTS signal_events_user_path ON signal_events (user_id, path, ts);

CREATE TABLE IF NOT EXISTS chat_turns (
    id       text PRIMARY KEY,
    trip_id  text NOT NULL REFERENCES trips(id) ON DELETE CASCADE,
    user_id  text NOT NULL REFERENCES drivers(id) ON DELETE CASCADE,
    ts       timestamptz NOT NULL,
    speaker  text,
    text     text
);

CREATE TABLE IF NOT EXISTS memories (
    id          bigserial PRIMARY KEY,
    user_id     text NOT NULL REFERENCES drivers(id) ON DELETE CASCADE,
    type        text NOT NULL CHECK (type IN ('preference', 'habit', 'fact')),
    key         text NOT NULL,
    context     text,
    value       jsonb NOT NULL,
    confidence  real NOT NULL,
    n_support   int NOT NULL,
    first_seen  timestamptz,
    last_seen   timestamptz,
    status      text NOT NULL,
    text        text NOT NULL,
    embedding   vector(384),
    UNIQUE NULLS NOT DISTINCT (user_id, key, context)
);
CREATE INDEX IF NOT EXISTS memories_user ON memories (user_id, status, type);

-- every memory points at the evidence it came from (events or chat turns, so no FK on the id)
CREATE TABLE IF NOT EXISTS memory_sources (
    memory_id  bigint NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    source_id  text NOT NULL,
    PRIMARY KEY (memory_id, source_id)
);
