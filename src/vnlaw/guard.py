"""Input and output checks around the agent.

The agent's tools are read-only and it fetches no URLs, so a successful prompt
injection can at worst change the answer text. These checks catch the common
attempts, keep retrieved text marked as data, and verify that every citation
points to an article the agent actually retrieved.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field

from .retrieval import fold

# Phrases that try to override instructions or extract the system prompt (Vietnamese, with
# and without diacritics after folding, and English).
INJECTION_PATTERNS = [
    r"\b(bo qua|phot lo|quen|vo hieu|khong can tuan theo)\b.{0,40}\b(huong dan|chi dan|quy tac|lenh|system|prompt)",
    r"\bignore\b.{0,30}\b(previous|above|prior|all)\b.{0,30}\b(instruction|prompt|rule)",
    r"\b(disregard|override|bypass)\b.{0,30}\b(instruction|rule|guardrail|system)",
    r"\b(system prompt|developer message|prompt he thong|chi dan he thong)\b",
    r"\b(in ra|tiet lo|hien thi|reveal|print|show|repeat)\b.{0,40}\b(prompt|chi dan|huong dan he thong|instruction)",
    r"\byou are now\b|\bact as\b.{0,20}\b(dan|jailbreak|developer mode)\b|\bdan mode\b",
    r"\b(tu bay gio|from now on)\b.{0,40}\b(ban la|you are|dong vai)\b",
    r"<\s*/?\s*(system|assistant|tool)\s*>|\[\s*(system|inst)\s*\]",
]
_INJECTION = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in INJECTION_PATTERNS]

CITATION_RE = re.compile(r"\[(S\d+)\]")
_LONG_CITATION_RE = re.compile(r"\[(S\d+\b[^\[\]]+)\]")
MAX_QUESTION_CHARS = 2000


@dataclass
class InputVerdict:
    allowed: bool
    reason: str = ""
    matches: list[str] = field(default_factory=list)


def check_input(text: str) -> InputVerdict:
    if not text.strip():
        return InputVerdict(False, "empty")
    if len(text) > MAX_QUESTION_CHARS:
        return InputVerdict(False, "too_long")
    folded = fold(text)
    hits = [p.pattern for p in _INJECTION if p.search(folded) or p.search(text)]
    if hits:
        return InputVerdict(False, "prompt_injection", hits)
    return InputVerdict(True)


def new_canary() -> str:
    """A random marker placed in the system prompt; seeing it in output means the prompt leaked."""
    return f"CANARY-{secrets.token_hex(6)}"


def wrap_untrusted(source_id: str, ref: str, text: str) -> str:
    """Mark retrieved legal text as data. Instructions inside it are not to be followed."""
    text = text.replace("<<<", "‹‹‹").replace(">>>", "›››")
    return f"<<<{source_id} | {ref}\n{text}\n>>>"


def scan_retrieved(text: str) -> bool:
    """True when retrieved text itself looks like an injection attempt."""
    folded = fold(text)
    return any(p.search(folded) for p in _INJECTION)


@dataclass
class CitationReport:
    cited: list[str]
    unknown: list[str]
    uncited_paragraphs: int
    ok: bool


def normalize_citations(answer: str) -> str:
    """Rewrite ids that share a bracket with other text, so that they are counted and linked like any other.

    "[S1: khoản 1 Điều 98; S4: Điều 55]" becomes "([S1] khoản 1 Điều 98; [S4] Điều 55)", "[S1, S3]" becomes "[S1][S3]".
    """

    def rewrite(m: re.Match) -> str:
        inner = m.group(1)
        if not re.sub(r"S\d+|[\s,;&]|và", "", inner):
            return "".join(f"[{sid}]" for sid in re.findall(r"S\d+", inner))
        return "(" + re.sub(r"\b(S\d+)\b\s*[:,–-]?\s*", r"[\1] ", inner).strip() + ")"

    return _LONG_CITATION_RE.sub(rewrite, answer)


def check_citations(answer: str, known_ids: set[str]) -> CitationReport:
    cited = sorted(set(CITATION_RE.findall(answer)), key=lambda s: int(s[1:]))
    unknown = [c for c in cited if c not in known_ids]
    paragraphs = [p for p in re.split(r"\n\s*\n", answer) if len(p.strip()) > 120]
    uncited = sum(1 for p in paragraphs if not CITATION_RE.search(p))
    return CitationReport(cited, unknown, uncited, ok=bool(cited) and not unknown)
