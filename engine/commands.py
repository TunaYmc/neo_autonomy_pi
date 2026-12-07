"""Thread-safe command queue and acknowledgment structures for FlightEngine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import queue
import threading
from typing import Any, Deque, Dict, Optional, Set


@dataclass(frozen=True)
class Command:
    cmd_id: int
    name: str
    args: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CommandAck:
    cmd_id: int
    ok: bool
    reason: str
    data: Dict[str, Any] = field(default_factory=dict)


class CommandQueue:
    """Bounded thread-safe command queue with command-id deduplication."""

    def __init__(self, max_recent_ids: int = 1024, max_queue_size: int = 256) -> None:
        self._queue: queue.Queue[Command] = queue.Queue(maxsize=max_queue_size)
        self._lock = threading.Lock()
        self._recent_order: Deque[int] = deque(maxlen=max_recent_ids)
        self._recent_set: Set[int] = set()

    def enqueue(self, cmd: Command) -> Optional[CommandAck]:
        """Enqueue command; returns immediate rejection CommandAck if duplicate or full."""
        with self._lock:
            if cmd.cmd_id in self._recent_set:
                return CommandAck(cmd.cmd_id, False, "duplicate_id")
            if len(self._recent_order) == self._recent_order.maxlen:
                oldest = self._recent_order.popleft()
                self._recent_set.discard(oldest)
            self._recent_order.append(cmd.cmd_id)
            self._recent_set.add(cmd.cmd_id)
        try:
            self._queue.put_nowait(cmd)
            return None
        except queue.Full:
            return CommandAck(cmd.cmd_id, False, "queue_full")

    def drain_all(self) -> list[Command]:
        items: list[Command] = []
        while True:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return items

    def qsize(self) -> int:
        return self._queue.qsize()
