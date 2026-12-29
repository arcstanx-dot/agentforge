"""Policy guard and PII redaction — compliance, not circumvention."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .instructions import detect_injection

_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\b1[3-9]\d{9}\b"), "[PHONE]"),
    (re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b"), "[CARD]"),
    (re.compile(r"\b\d{17}[\dXx]\b"), "[ID]"),
    (re.compile(r"(?i)(api[_ ]?key|secret|password|token)\s*[:=]\s*\S+"),
     r"\1=[REDACTED]"),
]


def redact_pii(text: str) -> str:
    for pat, repl in _PII:
        text = pat.sub(repl, text)
    return text


@dataclass
class GuardResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    cleaned: str = ""


class PolicyGuard:
    """Screens inbound text before it reaches memory or a model."""

    def __init__(self, extra_blocked: tuple[str, ...] = ()) -> None:
        self.extra_blocked = tuple(w.lower() for w in extra_blocked)

    def check(self, text: str) -> GuardResult:
        reasons = [f"injection pattern: {h}" for h in detect_injection(text)]
        low = text.lower()
        reasons += [f"blocked term: {w}" for w in self.extra_blocked
                    if w in low]
        return GuardResult(allowed=not reasons, reasons=reasons,
                           cleaned=redact_pii(text))
