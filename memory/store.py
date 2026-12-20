"""Memory storage: PostgreSQL + pgvector, plus an in-memory version with the same methods for tests.

Structured fields (user, type, key, context, value, confidence) are normal columns, so filters are
plain SQL. The memory text gets an embedding for the semantic part of the search.

    PgStore("postgresql://drivesense:drivesense@localhost:5432/drivesense")
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .embed import embed
from .schema import Memory

SCHEMA_SQL = Path(__file__).with_name("schema.sql")


def _ts(trip: dict, t: int) -> str:
    return datetime.fromtimestamp(datetime.fromisoformat(trip["start"]).timestamp() + t).isoformat()


def _context_ok(m_ctx: str | None, contexts: list[str] | None) -> bool:
    return m_ctx is None or contexts is None or m_ctx in contexts


class InMemoryStore:
    def __init__(self, fake_embeddings: bool = False):
        self.fake = fake_embeddings
        self.mem: list[Memory] = []
        self.vecs: dict[int, np.ndarray] = {}
        self.events: list[dict] = []
        self.chat: list[dict] = []
        self._next = 1

    def add_trips(self, trips: list[dict]) -> None:
        for t in trips:
            self.events += [dict(e, user=t["user"], ts=_ts(t, e["t"])) for e in t["events"]]
            self.chat += [dict(c, user=t["user"], ts=_ts(t, c["t"])) for c in t["chat"]]

    def replace_memories(self, user: str | None, memories: list[Memory]) -> None:
        self.mem = [m for m in self.mem if user is not None and m.user != user]
        vecs = embed([m.search_text for m in memories], fake=self.fake)
        for m, v in zip(memories, vecs):
            m.id = self._next
            self._next += 1
            self.mem.append(m)
            self.vecs[m.id] = v

    def write_memory(self, m: Memory) -> Memory:
        self.mem = [x for x in self.mem if not (x.user == m.user and x.key == m.key and x.context == m.context)]
        m.id = self._next
        self._next += 1
        self.mem.append(m)
        self.vecs[m.id] = embed([m.search_text], fake=self.fake)[0]
        return m

    def memories(self, user: str, type: str | None = None, status: str | None = "active") -> list[Memory]:
        return [m for m in self.mem if m.user == user and (type is None or m.type == type)
                and (status is None or m.status == status)]

    def search(self, user: str, query: str, contexts: list[str] | None = None, k: int = 5,
               types: list[str] | None = None) -> list[tuple[Memory, float]]:
        q = embed([query], fake=self.fake)[0]
        cands = [m for m in self.memories(user) if _context_ok(m.context, contexts)
                 and (types is None or m.type in types)]
        scored = [(m, 0.85 * float(self.vecs[m.id] @ q) + 0.15 * m.confidence) for m in cands]
        return sorted(scored, key=lambda x: -x[1])[:k]

    def signal_history(self, user: str, path: str, start: str | None = None, end: str | None = None) -> list[dict]:
        return [{"ts": e["ts"], "value": e["value"], "zone": e["zone"], "id": e["id"]} for e in self.events
                if e["user"] == user and e["path"] == path
                and (start is None or e["ts"] >= start) and (end is None or e["ts"] <= end)]

    def sources(self, memory_id: int) -> list[dict]:
        m = next((x for x in self.mem if x.id == memory_id), None)
        ids = set(m.source_events) if m else set()
        return [x for x in self.events + self.chat if x["id"] in ids]

    def forget(self, memory_id: int) -> bool:
        n = len(self.mem)
        self.mem = [m for m in self.mem if m.id != memory_id]
        return len(self.mem) < n

    def delete_user(self, user: str) -> None:
        self.mem = [m for m in self.mem if m.user != user]
        self.events = [e for e in self.events if e["user"] != user]
        self.chat = [c for c in self.chat if c["user"] != user]


class PgStore:
    def __init__(self, dsn: str, fake_embeddings: bool = False, wait_s: float = 60):
        import psycopg
        from pgvector.psycopg import register_vector

        self.fake = fake_embeddings
        # in docker-compose / Kubernetes the database may still be starting: retry for a while
        deadline = time.monotonic() + wait_s
        while True:
            try:
                self.conn = psycopg.connect(dsn, autocommit=True, connect_timeout=5)
                break
            except psycopg.OperationalError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(2)
        self.conn.execute(SCHEMA_SQL.read_text())
        register_vector(self.conn)

    def add_trips(self, trips: list[dict]) -> None:
        with self.conn.cursor() as cur:
            users = {t["user"] for t in trips}
            cur.executemany("INSERT INTO drivers (id) VALUES (%s) ON CONFLICT DO NOTHING", [(u,) for u in users])
            cur.executemany(
                "INSERT INTO trips VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                [(t["trip_id"], t["user"], t["start"], t["purpose"], t["time_of_day"], t["outside_temp"],
                  t["passengers"]) for t in trips])
            cur.executemany(
                "INSERT INTO signal_events VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                [(e["id"], t["trip_id"], t["user"], _ts(t, e["t"]), e["path"], json.dumps(e["value"]), e["zone"])
                 for t in trips for e in t["events"]])
            cur.executemany(
                "INSERT INTO chat_turns VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                [(c["id"], t["trip_id"], t["user"], _ts(t, c["t"]), c["speaker"], c["text"])
                 for t in trips for c in t["chat"]])

    def _insert(self, cur, m: Memory, vec) -> None:
        cur.execute(
            """INSERT INTO memories (user_id, type, key, context, value, confidence, n_support,
                                     first_seen, last_seen, status, text, embedding)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (user_id, key, context) DO UPDATE SET
                 type=EXCLUDED.type, value=EXCLUDED.value, confidence=EXCLUDED.confidence,
                 n_support=EXCLUDED.n_support, first_seen=EXCLUDED.first_seen, last_seen=EXCLUDED.last_seen,
                 status=EXCLUDED.status, text=EXCLUDED.text, embedding=EXCLUDED.embedding
               RETURNING id""",
            (m.user, m.type, m.key, m.context, json.dumps(m.value), m.confidence, m.n_support,
             m.first_seen, m.last_seen, m.status, m.text, vec))
        m.id = cur.fetchone()[0]
        cur.execute("DELETE FROM memory_sources WHERE memory_id = %s", (m.id,))
        cur.executemany("INSERT INTO memory_sources VALUES (%s,%s) ON CONFLICT DO NOTHING",
                        [(m.id, s) for s in m.source_events])

    def replace_memories(self, user: str | None, memories: list[Memory]) -> None:
        vecs = embed([m.search_text for m in memories], fake=self.fake)
        with self.conn.transaction(), self.conn.cursor() as cur:
            if user is None:
                cur.execute("DELETE FROM memories")
            else:
                cur.execute("DELETE FROM memories WHERE user_id = %s", (user,))
            cur.executemany("INSERT INTO drivers (id) VALUES (%s) ON CONFLICT DO NOTHING",
                            [(u,) for u in {m.user for m in memories}])
            for m, v in zip(memories, vecs):
                self._insert(cur, m, v)

    def write_memory(self, m: Memory) -> Memory:
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute("INSERT INTO drivers (id) VALUES (%s) ON CONFLICT DO NOTHING", (m.user,))
            self._insert(cur, m, embed([m.search_text], fake=self.fake)[0])
        return m

    @staticmethod
    def _row(r) -> Memory:
        (id_, user, type_, key, ctx, value, conf, n, first, last, status) = r
        return Memory(user, type_, key, value, ctx, conf, [], n,
                      first.isoformat() if first else None, last.isoformat() if last else None, status, id_)

    COLS = "id, user_id, type, key, context, value, confidence, n_support, first_seen, last_seen, status"

    def memories(self, user: str, type: str | None = None, status: str | None = "active") -> list[Memory]:
        rows = self.conn.execute(
            f"""SELECT {self.COLS} FROM memories WHERE user_id = %s
                AND (%s::text IS NULL OR type = %s) AND (%s::text IS NULL OR status = %s)
                ORDER BY confidence DESC""", (user, type, type, status, status)).fetchall()
        return [self._row(r) for r in rows]

    def search(self, user: str, query: str, contexts: list[str] | None = None, k: int = 5,
               types: list[str] | None = None) -> list[tuple[Memory, float]]:
        q = embed([query], fake=self.fake)[0]
        rows = self.conn.execute(
            f"""SELECT {self.COLS}, 0.85 * (1 - (embedding <=> %s)) + 0.15 * confidence AS score
                FROM memories
                WHERE user_id = %s AND status = 'active'
                  AND (context IS NULL OR %s::text[] IS NULL OR context = ANY(%s))
                  AND (%s::text[] IS NULL OR type = ANY(%s))
                ORDER BY score DESC LIMIT %s""",
            (q, user, contexts, contexts, types, types, k)).fetchall()
        return [(self._row(r[:-1]), float(r[-1])) for r in rows]

    def signal_history(self, user: str, path: str, start: str | None = None, end: str | None = None) -> list[dict]:
        rows = self.conn.execute(
            """SELECT ts, value, zone, id FROM signal_events
               WHERE user_id = %s AND path = %s AND (%s::timestamptz IS NULL OR ts >= %s)
                 AND (%s::timestamptz IS NULL OR ts <= %s) ORDER BY ts""",
            (user, path, start, start, end, end)).fetchall()
        return [{"ts": r[0].isoformat(), "value": r[1], "zone": r[2], "id": r[3]} for r in rows]

    def sources(self, memory_id: int) -> list[dict]:
        rows = self.conn.execute(
            """SELECT s.source_id, e.path, e.value, c.speaker, c.text
               FROM memory_sources s
               LEFT JOIN signal_events e ON e.id = s.source_id
               LEFT JOIN chat_turns c ON c.id = s.source_id
               WHERE s.memory_id = %s ORDER BY s.source_id""", (memory_id,)).fetchall()
        return [{k: v for k, v in zip(("id", "path", "value", "speaker", "text"), r) if v is not None} for r in rows]

    def forget(self, memory_id: int) -> bool:
        return self.conn.execute("DELETE FROM memories WHERE id = %s", (memory_id,)).rowcount > 0

    def delete_user(self, user: str) -> None:
        self.conn.execute("DELETE FROM drivers WHERE id = %s", (user,))   # cascades to everything


def open_store(dsn: str | None, fake_embeddings: bool = False):
    return PgStore(dsn, fake_embeddings) if dsn else InMemoryStore(fake_embeddings)
