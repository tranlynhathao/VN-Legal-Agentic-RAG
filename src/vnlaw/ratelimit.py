"""Server-side quota for questions that reach the LLM.

Two limits, both kept in this process:
- per client: at most ``per_client`` questions in any sliding ``window_s`` seconds;
- whole server: at most ``daily_total`` questions per UTC day, which bounds spending even when a
  client changes its address or forges a forwarding header.
"""

from __future__ import annotations

import ipaddress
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
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.time,
    ):
        self.per_client = per_client
        self.window_s = window_s
        self.daily_total = daily_total
        self.max_clients = max_clients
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
            if client not in self._recent and len(self._recent) >= self.max_clients:
                self._prune(now)
                if len(self._recent) >= self.max_clients:
                    return "daily"  # too many distinct addresses at once: treat as a flood
            recent = self._recent[client]
            while recent and recent[0] <= now - self.window_s:
                recent.popleft()
            if len(recent) >= self.per_client:
                return "client"
            recent.append(now)
            self._today += 1
            return None

    def _prune(self, now: float) -> None:
        for key in [k for k, q in self._recent.items() if not q or q[-1] <= now - self.window_s]:
            del self._recent[key]


def client_id(headers: dict | None, host: str | None, trusted_proxies: int = 0) -> str:
    """The caller's address, as seen by the nearest proxy we trust.

    Each proxy appends the address it received the request from to X-Forwarded-For, so only the
    rightmost ``trusted_proxies`` entries were written by infrastructure; anything left of them can be
    forged by the client. With no trusted proxy, the socket peer is the caller.
    """
    candidate = host
    if trusted_proxies > 0:
        hops = [h.strip() for h in (headers or {}).get("x-forwarded-for", "").split(",") if h.strip()]
        if len(hops) >= trusted_proxies:
            candidate = hops[-trusted_proxies]
    try:
        return str(ipaddress.ip_address((candidate or "").strip()))
    except ValueError:
        return "unknown"
