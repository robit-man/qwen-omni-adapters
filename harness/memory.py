"""Voice memory: durable source capture and asynchronous derived semantic state.

Every source event commits before model-dependent indexing. The old semantic
cache may merge or fade while the source journal retains distinct occurrences.
Historical recall uses the owner-scoped conversation_search tool and applies
explicit time constraints before hybrid retrieval. See harness.history.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from harness.history import ConversationHistory
from qwen_omni_adapters.idle_power import IdlePowerBudget

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
GIB_IN_BYTES = 1024**3

# How close two memories must be before they are treated as the same thing.
MERGE_SIMILARITY = 0.93
# Below this, a memory is not related enough to be worth interrupting with.
RECALL_FLOOR = 0.45
# A memory earns this much strength each time it turns out to be the answer.
REINFORCEMENT = 0.35
# And loses this share of its strength per day of never being needed.
DAILY_DECAY = 0.02
# Forgotten only once it has been both weak and unused for a long time.
FORGET_BELOW = 0.08


@dataclass
class Memory:
    """One thing worth remembering, and how well it has held up."""

    id: int
    text: str
    kind: str
    created_at: float
    last_used_at: float
    uses: int
    strength: float
    similarity: float = 0.0

    def age_days(self, now: float | None = None) -> float:
        return max(0.0, ((now or time.time()) - self.created_at) / 86400.0)

    def when(self, now: float | None = None) -> str:
        """When this was remembered, phrased the way a person would say it.

        Both the relative and the absolute form: "yesterday" is what makes a
        memory feel placed in time, and the date is what makes it checkable.
        A model handed "three weeks ago" with no date cannot reason about it
        against today, and a model handed only a timestamp has to do the
        arithmetic itself.
        """

        moment = datetime.fromtimestamp(self.created_at).astimezone()
        current = datetime.fromtimestamp(time.time() if now is None else now).astimezone()
        today = current.date()
        days = (today - moment.date()).days
        clock = moment.strftime("%H:%M")
        if days <= 0:
            return f"today at {clock}"
        if days == 1:
            return f"yesterday at {clock}"
        if days < 7:
            return f"{moment.strftime('%A')} at {clock} ({days} days ago)"
        if moment.year == current.year:
            return moment.strftime(f"%-d %B at {clock}")
        return moment.strftime(f"%-d %B %Y at {clock}")

    def stamped(self, now: float | None = None) -> str:
        """The memory with its moment attached, for showing to the model.

        The timestamp is kept out of the embedded text on purpose. Retrieval
        works on what a memory is about, and prefixing every one of them with
        a date makes them all look slightly alike -- the dates become a shared
        feature competing with the meaning. Storing the moment beside the text
        and attaching it at the point of use keeps recall sharp and still
        leaves nothing undated.
        """

        return f"[{self.when(now)}] {self.text}"

    def score(self, now: float | None = None) -> float:
        """Relevance, tempered by how well this memory has held up.

        Similarity decides what is even a candidate; strength decides which of
        several relevant memories is the one worth saying. Recency breaks ties
        so a fact restated today outranks the same fact from a year ago.
        """

        now = now or time.time()
        idle_days = max(0.0, (now - self.last_used_at) / 86400.0)
        freshness = 1.0 / (1.0 + idle_days / 30.0)
        return self.similarity * (0.65 + 0.25 * self.strength + 0.10 * freshness)


class Embedder:
    """Turns text into a vector, through whatever service is configured.

    Kept behind an interface because the choice is a deployment detail: the
    omni package itself is a chat and perception model, not an encoder, and
    using it for this ranked unrelated sentences within 0.002 of each other.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "nomic-embed-text",
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=timeout_s)
        self._warned = False
        self._payload_gib: float | None = None

    def close(self) -> None:
        self._client.close()

    def payload_gib(self) -> float:
        """Return the installed encoder payload reported by Ollama.

        This is used only for admission, never as a fixed device assumption.
        A failed inventory returns zero; the caller still retains the
        model-derived comprehension reserve and retries the inventory later.
        """

        if self._payload_gib is not None:
            return self._payload_gib
        try:
            response = self._client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            models = response.json().get("models")
            if isinstance(models, list):
                wanted = self.model.split(":", 1)[0]
                for item in models:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name") or item.get("model") or "")
                    size = item.get("size")
                    if name.split(":", 1)[0] == wanted and isinstance(size, int):
                        self._payload_gib = max(0.0, size / GIB_IN_BYTES)
                        return self._payload_gib
        except Exception:  # noqa: BLE001 - admission remains conservative
            logger.debug("could not inventory memory encoder payload", exc_info=True)
        return 0.0

    def __call__(self, text: str) -> list[float] | None:
        text = " ".join((text or "").split())
        if not text:
            return None
        try:
            response = self._client.post(
                f"{self.base_url}/api/embeddings",
                # The live Omni/TTS stack needs the unified-memory headroom.
                # Never leave the auxiliary encoder resident after this
                # background write.
                json={
                    "model": self.model,
                    "prompt": text[:4000],
                    "keep_alive": 0,
                },
            )
            response.raise_for_status()
            vector = response.json().get("embedding")
        except Exception as error:  # noqa: BLE001 - memory is never load-bearing
            if not self._warned:
                logger.warning(
                    "memory is disabled: the embedder is unreachable (%s)", error
                )
                self._warned = True
            return None
        self._warned = False
        return vector if isinstance(vector, list) and vector else None


def _cosine(left: Iterable[float], right: Iterable[float]) -> float:
    left = list(left)
    right = list(right)
    if len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    magnitude = math.sqrt(sum(a * a for a in left)) * math.sqrt(
        sum(b * b for b in right)
    )
    return dot / magnitude if magnitude else 0.0


class MemoryStore:
    """Everything remembered, and the arithmetic that keeps it honest.

    SQLite with vectors as blobs: the working set here is a conversation's
    worth of memories, not a corpus, so a linear scan costs less than the
    dependency an index would add.
    """

    def __init__(self, path: Path, embedder: Embedder | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or Embedder()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._prepare()
        self.history = ConversationHistory(self.path)

    def close(self) -> None:
        self.history.close()
        self._db.close()
        self.embedder.close()

    def _prepare(self) -> None:
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id           INTEGER PRIMARY KEY,
                text         TEXT NOT NULL,
                kind         TEXT NOT NULL DEFAULT 'turn',
                vector       BLOB NOT NULL,
                created_at   REAL NOT NULL,
                last_used_at REAL NOT NULL,
                uses         INTEGER NOT NULL DEFAULT 0,
                strength     REAL NOT NULL DEFAULT 0.5
            );
            CREATE INDEX IF NOT EXISTS memories_recent
                ON memories (last_used_at DESC);
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            """
        )
        self._db.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema', ?)",
            (str(SCHEMA_VERSION),),
        )
        if "decayed_at" not in {r[1] for r in self._db.execute("PRAGMA table_info(memories)")}:
            self._db.execute("ALTER TABLE memories ADD COLUMN decayed_at REAL NOT NULL DEFAULT 0")
        self._db.commit()

    # -- writing ---------------------------------------------------------

    def remember(self, text: str, *, kind: str = "turn") -> int | None:
        """Commit a source event before attempting derived semantic indexing."""

        if not str(text).strip():
            return None
        event_id = self.history.append(text, kind=kind)
        return self.index_event(event_id, text, kind=kind)

    def index_event(self, event_id: int, text: str, *, kind: str = "turn") -> int | None:
        """Index an already durable event; an unavailable encoder loses no text."""

        text = " ".join((text or "").split())
        if not text:
            return None
        vector = self.embedder(text)
        self.history.vector(event_id, vector)
        if vector is None:
            return None

        existing = self._nearest(vector, limit=1)
        if existing and existing[0].similarity >= MERGE_SIMILARITY:
            # The same thing said again. One stronger memory beats two rivals.
            self._reinforce(existing[0].id, text=max(text, existing[0].text, key=len))
            if len(text) >= len(existing[0].text):
                self._db.execute("UPDATE memories SET vector=? WHERE id=?",
                                 (json.dumps(vector).encode(), existing[0].id))
                self._db.commit()
            self.history.link(event_id, existing[0].id)
            return existing[0].id

        now = time.time()
        cursor = self._db.execute(
            "INSERT INTO memories (text, kind, vector, created_at, last_used_at,"
            " uses, strength) VALUES (?, ?, ?, ?, ?, 0, 0.5)",
            (text, kind, json.dumps(vector).encode(), now, now),
        )
        self._db.commit()
        memory_id = int(cursor.lastrowid)
        self.history.link(event_id, memory_id)
        return memory_id

    def search_history(self, query: str = "", **options: Any) -> dict[str, Any]:
        """Time-filtered hybrid search over source events, independent of decay."""
        vector = self.embedder(query) if query.strip() else None
        return self.history.search(query, vector=vector, **options)

    def _reinforce(self, memory_id: int, *, text: str | None = None) -> None:
        now = time.time()
        if text is None:
            self._db.execute(
                "UPDATE memories SET uses = uses + 1, last_used_at = ?,"
                " strength = MIN(1.0, strength + ?) WHERE id = ?",
                (now, REINFORCEMENT, memory_id),
            )
        else:
            self._db.execute(
                "UPDATE memories SET uses = uses + 1, last_used_at = ?,"
                " strength = MIN(1.0, strength + ?), text = ? WHERE id = ?",
                (now, REINFORCEMENT, text, memory_id),
            )
        self._db.commit()

    # -- reading ---------------------------------------------------------

    def _rows(self) -> list[sqlite3.Row]:
        return list(self._db.execute("SELECT * FROM memories"))

    def _nearest(self, vector: list[float], limit: int) -> list[Memory]:
        found: list[Memory] = []
        for row in self._rows():
            try:
                stored = json.loads(bytes(row["vector"]).decode())
            except (ValueError, UnicodeDecodeError):
                continue
            memory = Memory(
                id=int(row["id"]),
                text=row["text"],
                kind=row["kind"],
                created_at=float(row["created_at"]),
                last_used_at=float(row["last_used_at"]),
                uses=int(row["uses"]),
                strength=float(row["strength"]),
                similarity=_cosine(vector, stored),
            )
            found.append(memory)
        found.sort(key=lambda item: item.similarity, reverse=True)
        return found[:limit]

    def recall(
        self, query: str, *, limit: int = 4, floor: float = RECALL_FLOOR
    ) -> list[Memory]:
        """What this turn is actually about, from everything remembered.

        Nothing here inspects the words for intent. A question about a dog
        surfaces the dog because the sentences are close in meaning, which is
        also why it works for a phrasing nobody anticipated.
        """

        vector = self.embedder(query)
        if vector is None:
            return []
        candidates = [
            memory
            for memory in self._nearest(vector, limit=max(limit * 4, 16))
            if memory.similarity >= floor
        ]
        now = time.time()
        candidates.sort(key=lambda item: item.score(now), reverse=True)
        chosen = candidates[:limit]
        for memory in chosen:
            self._reinforce(memory.id)
        return chosen

    # -- keeping it a memory rather than a log ---------------------------

    def decay(self) -> int:
        """Let unused memories fade, and drop the ones that faded to nothing.

        Age alone never forgets anything: something said once and asked about
        a year later is exactly what this is for. What fades is what has
        repeatedly failed to be relevant.
        """

        now = time.time()
        removed = 0
        for row in self._rows():
            baseline = max(float(row["last_used_at"]), float(row["decayed_at"]))
            idle_days = max(0.0, (now - baseline) / 86400.0)
            if idle_days < 1.0:
                continue
            strength = float(row["strength"]) * ((1.0 - DAILY_DECAY) ** idle_days)
            if strength < FORGET_BELOW and int(row["uses"]) == 0:
                self._db.execute("DELETE FROM memories WHERE id = ?", (row["id"],))
                removed += 1
            else:
                self._db.execute(
                    "UPDATE memories SET strength = ?,decayed_at=? WHERE id = ?",
                    (strength, now, row["id"]),
                )
        self._db.commit()
        return removed

    def stats(self) -> dict[str, Any]:
        row = self._db.execute(
            "SELECT COUNT(*) AS total, AVG(strength) AS strength,"
            " MIN(created_at) AS oldest FROM memories"
        ).fetchone()
        return {
            "memories": int(row["total"] or 0),
            "mean_strength": round(float(row["strength"] or 0.0), 3),
            "oldest_days": round(
                (time.time() - float(row["oldest"])) / 86400.0, 2
            )
            if row["oldest"]
            else 0.0,
        }


class PassiveMemory:
    """Persist completed exchanges without making a live turn wait.

    The worker remains asynchronous, but scheduling matters as much as the
    thread boundary: loading an encoder while Omni is still answering can kill
    the adapter on a unified-memory host. The host therefore reserves explicit
    headroom for this small encoder. Writes queue only after answer, tools, and
    TTS are complete. Retrieval belongs to an explicit current-query memory
    tool; automatically carrying a result into the next turn is off by one.
    """

    def __init__(
        self,
        path: Path,
        *,
        store_factory: Callable[[Path], MemoryStore] = MemoryStore,
        max_pending: int = 64,
    ) -> None:
        self.path = Path(path)
        self.history = ConversationHistory(self.path)
        self._store_factory = store_factory
        self._jobs: queue.Queue[tuple[int, str, str]] = queue.Queue(maxsize=max_pending)
        self._closed = threading.Event()
        self._warned_full = False
        self._admit: Callable[[float], bool] | None = None
        self._idle_power = IdlePowerBudget()
        self._thread = threading.Thread(
            target=self._work,
            name="omni-passive-memory",
            daemon=True,
        )
        self._thread.start()

    @staticmethod
    def _key(text: str) -> str:
        return " ".join((text or "").split())

    def _submit(self, event_id: int, text: str, kind: str) -> None:
        if self._closed.is_set() or not text:
            return
        try:
            self._jobs.put_nowait((event_id, text, kind))
            self._warned_full = False
        except queue.Full:
            if not self._warned_full:
                logger.warning("memory indexing queue is full; durable events will retry from SQLite")
                self._warned_full = True

    def remember(self, text: str, *, kind: str = "turn", source: dict[str, Any] | None = None,
                 occurred_at: float | None = None) -> None:
        """Commit bounded local text, then queue optional model-dependent work."""
        if self._closed.is_set() or not text.strip():
            return
        event_id = self.history.append(text, kind=kind, source=source, occurred_at=occurred_at)
        self._submit(event_id, self._key(text), kind)

    def set_admission(self, callback: Callable[[float], bool] | None) -> None:
        """Gate encoder residency without ever blocking the conversation."""

        self._admit = callback

    def close(self) -> None:
        """Drain the tiny local journal queue during service shutdown."""

        self._closed.set()
        self._thread.join(timeout=1.0)

    def _work(self) -> None:
        store: MemoryStore | None = None
        try:
            store = self._store_factory(self.path)
            faded = store.decay()
            logger.info(
                "deferred semantic memory storage ready: %s at %s%s",
                store.stats(),
                self.path,
                f"; {faded} forgotten" if faded else "",
            )
            while not (self._closed.is_set() and self._jobs.empty()):
                self._idle_power.can_start()
                try:
                    event_id, text, kind = self._jobs.get(timeout=0.2)
                    queued = True
                except queue.Empty:
                    pending = (self.history.pending() if self._admit is not None
                               and callable(getattr(store, "index_event", None))
                               and not self._closed.is_set() else None)
                    if pending is None:
                        self.history.consolidate(2)
                        continue
                    event_id, text, kind = pending
                    queued = False
                try:
                    embedder = getattr(store, "embedder", None)
                    payload = getattr(embedder, "payload_gib", None)
                    required_gib = float(payload()) if callable(payload) else 0.0
                    while (
                        not self._closed.is_set()
                        and (not self._idle_power.can_start()
                             or self._admit is not None and not self._admit(required_gib))
                    ):
                        # Work stays queued. If conversation or agent work is
                        # active, or live memory is tight, semantic memory waits.
                        self._closed.wait(0.25)
                    if self._closed.is_set():
                        continue
                    index_event = getattr(store, "index_event", None)
                    started_at = self._idle_power.clock()
                    try:
                        if callable(index_event):
                            index_event(event_id, text, kind=kind)
                        else:
                            store.remember(text, kind=kind)
                    finally:
                        self._idle_power.record_work(started_at)
                    self.history.consolidate(2)
                except Exception as error:  # noqa: BLE001 - strictly best effort
                    logger.warning("background memory write failed: %s", error)
                finally:
                    if queued:
                        self._jobs.task_done()
        except Exception as error:  # noqa: BLE001 - memory cannot break the call
            logger.warning("memory is disabled: background startup failed (%s)", error)
        finally:
            if store is not None:
                try:
                    store.close()
                except Exception:  # noqa: BLE001 - process teardown is best effort
                    logger.debug("could not close memory store", exc_info=True)
            self.history.close()


def memory_capacity_available(
    calibration_path: Path,
    encoder_payload_gib: float,
    *,
    meminfo: Path = Path("/proc/meminfo"),
) -> bool:
    """Admit the auxiliary encoder from live capacity and model calibration.

    The reserve is one current-window KV allocation, derived from the GGUF
    slope and the context actually loaded. No board-size or fixed GiB constant
    is involved. Missing calibration fails closed because memory is optional.
    """

    try:
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        sample = calibration["last_sample"]
        context = int(sample["context_tokens"])
        kv = float(calibration["kv_gib_per_token"])
        slots = max(1, int(sample.get("parallel_slots") or 1))
        lines = meminfo.read_text(encoding="utf-8").splitlines()
        available_kib = next(
            float(line.partition(":")[2].strip().split()[0])
            for line in lines
            if line.partition(":")[0] == "MemAvailable"
        )
    except (OSError, ValueError, TypeError, KeyError, StopIteration):
        return False
    available_gib = available_kib / (1024 * 1024)
    model_reserve_gib = context * kv * slots
    return available_gib >= model_reserve_gib + max(0.0, encoder_payload_gib)
