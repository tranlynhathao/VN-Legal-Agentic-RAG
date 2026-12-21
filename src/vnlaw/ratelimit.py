"""Server-side quota for questions that reach the LLM.

Two limits, both kept in this process:
- per client: at most ``per_client`` questions in any sliding ``window_s`` seconds;
- whole server: at most ``daily_total`` questions per UTC day, which bounds spending even when a
  client changes its address or forges a forwarding header.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable


class QuestionQuota:
    def __init__(
        self,
        per_client: int = 15,
        window_s: float = 3600.0,
        daily_total: int = 500,
        clock: Callable[[], float] = time.time,
    ):
        self.per_client = per_client
        self.window_s = window_s
        self.daily_total = daily_total
        self.clock = clock
        self._lock = threading.Lock()
        self._recent: dict[str, deque[float]] = defaultdict(deque)
        self._day = -1
        self._today = 0

    def take(self, client: str) -> str | None:
        """Count one question for ``client``; return None if allowed, else "client" or "daily"."""
        now = self.clock()
        with self._lock:
            day = int(now // 86400)
            if day != self._day:
                self._day, self._today = day, 0
                self._recent.clear()
            if self._today >= self.daily_total:
                return "daily"
            recent = self._recent[client]
            while recent and recent[0] <= now - self.window_s:
                recent.popleft()
            if len(recent) >= self.per_client:
                return "client"
            recent.append(now)
            self._today += 1
            return None


def client_id(headers: dict | None, host: str | None) -> str:
    """The caller's address: the first X-Forwarded-For entry behind a proxy (Hugging Face Spaces), else the socket peer."""
    forwarded = (headers or {}).get("x-forwarded-for", "")
    first = forwarded.split(",")[0].strip()
    return first or host or "unknown"
