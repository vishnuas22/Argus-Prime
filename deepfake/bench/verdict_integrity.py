"""Verdict-integrity guards for the serving court.

A verdict may commit only when every required instrument was actually
available. These helpers are stdlib-only at import time so the CLI, API and
benchmark paths can all use them without loading the vendored backend; the
schema import (the canonical three-class hypothesis list) is lazy.
"""
import math

_BENIGN_UNAVAILABLE = frozenset({"no_face"})


class AlphaError(ValueError):
    """An invalid conformal alpha was supplied at a trust boundary."""


def validate_alpha(value, *, source="alpha") -> float | None:
    """Return a valid conformal alpha, or raise :class:`AlphaError`.

    ``None`` is a valid "not supplied" value. Everything else must be a finite
    float strictly inside (0, 1) — alpha outside that range disables or
    inverts abstention, so it is never accepted at a boundary.
    """
    if value is None:
        return None
    try:
        alpha = float(value)
    except (TypeError, ValueError):
        raise AlphaError(
            f"{source} must satisfy 0 < alpha < 1 (got {value!r})") from None
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise AlphaError(
            f"{source} must satisfy 0 < alpha < 1 (got {value!r})")
    return alpha


def _reason_code(reason) -> str:
    code = str(reason or "").split(":", 1)[0].strip()
    if not code or "/" in code or "\\" in code:
        return "unavailable"
    return code


def instrument_failures(outputs, required_ids) -> list[dict]:
    """Required instruments that are absent or unavailable.

    ``no_face`` is legitimate coverage (the face probe was not applicable),
    not an instrument failure. A required module that did not register at all
    is always a failure.
    """
    by_id = {}
    for out in outputs or []:
        mid = getattr(out, "module_id", None)
        if mid is not None:
            by_id[mid] = out
    failures = []
    for mid in required_ids or []:
        out = by_id.get(mid)
        if out is None:
            failures.append({"module": mid, "state": "absent",
                             "reason": "not_registered"})
            continue
        reason = getattr(out, "unavailable_reason", None)
        if reason is not None and reason not in _BENIGN_UNAVAILABLE:
            failures.append({"module": mid, "state": "unavailable",
                             "reason": _reason_code(reason)})
    return failures


def suppress_verdict(core, failures):
    """Fail closed: force abstention over all hypotheses, keep probabilities."""
    if not failures:
        return core
    from schemas import HYPOTHESES
    core.abstained = True
    core.hypothesis_set = list(HYPOTHESES)
    core.trust_score = 0.0
    core.conformal.set = list(HYPOTHESES)
    return core


def apply_integrity(core, outputs, required_ids):
    failures = instrument_failures(outputs, required_ids)
    return suppress_verdict(core, failures), failures
