"""Fast tier: verdict-integrity guards (fail-closed serving contract)."""
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from verdict_integrity import (
    AlphaError,
    apply_integrity,
    instrument_failures,
    suppress_verdict,
    validate_alpha,
)

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("value", [0.1, 0.209291, 0.999, None])
def test_validate_alpha_accepts_valid(value):
    out = validate_alpha(value)
    if value is None:
        assert out is None
    else:
        assert out == pytest.approx(float(value))


@pytest.mark.parametrize("value", [0, 1, -1, 2.0, math.nan, math.inf, "nope"])
def test_validate_alpha_rejects_invalid(value):
    with pytest.raises(AlphaError) as ctx:
        validate_alpha(value)
    assert "0 < alpha < 1" in str(ctx.value)


def _out(module_id, reason=None):
    return SimpleNamespace(module_id=module_id, unavailable_reason=reason)


def test_instrument_failures_benign_no_face():
    outputs = [_out("metadata"), _out("face_probe", "no_face")]
    assert instrument_failures(outputs, ["metadata", "face_probe"]) == []


@pytest.mark.parametrize("reason,code", [
    ("internal_error: boom", "internal_error"),
    ("import_error: torch missing", "import_error"),
    ("backbone_unavailable", "backbone_unavailable"),
])
def test_instrument_failures_unavailable_is_fatal(reason, code):
    failures = instrument_failures(
        [_out("metadata"), _out("probe", reason)], ["metadata", "probe"])
    assert failures == [{"module": "probe", "state": "unavailable",
                         "reason": code}]


def test_instrument_failures_absent_is_fatal():
    assert instrument_failures([_out("metadata")], ["metadata", "missing"]) == [
        {"module": "missing", "state": "absent",
         "reason": "not_registered"}]


def test_suppress_verdict_fail_closed_keeps_probabilities():
    core = SimpleNamespace(
        abstained=False,
        hypothesis_set=["camera_original"],
        trust_score=0.9,
        risk_score=0.1,
        probabilities={"camera_original": 0.933,
                       "ai_generated": 0.04, "manipulated": 0.027},
        conformal=SimpleNamespace(set=["camera_original"], alpha=0.209291),
    )
    failures = [{"module": "probe", "state": "unavailable",
                 "reason": "import_error"}]
    out = suppress_verdict(core, failures)
    assert out is core
    assert out.abstained is True
    assert out.hypothesis_set == [
        "camera_original", "ai_generated", "manipulated"]
    assert out.trust_score == 0.0
    assert out.conformal.set == [
        "camera_original", "ai_generated", "manipulated"]
    assert out.probabilities == {"camera_original": 0.933,
                                 "ai_generated": 0.04, "manipulated": 0.027}
    assert out.risk_score == 0.1


def test_apply_integrity_returns_failures():
    core = SimpleNamespace(abstained=False, hypothesis_set=[],
                           trust_score=1.0, conformal=SimpleNamespace(set=[]))
    out, failures = apply_integrity(core, [_out("metadata", "no_face")],
                                    ["metadata"])
    assert out.abstained is False
    assert failures == []


def test_video_scored_requires_numeric_p_and_votes():
    from argus_detect import _video_scored
    assert _video_scored(0.9, {"n_voting_identities": 0}) is False
    assert _video_scored(None, {"n_voting_identities": 3}) is False
    assert _video_scored(0.5, {"n_voting_identities": 2}) is True


def test_cli_rejects_invalid_alpha_before_file_work():
    proc = subprocess.run(
        [sys.executable, str(REPO / "deepfake" / "argus_detect.py"),
         "--alpha", "2.0", str(REPO / "definitely_missing_file.jpg")],
        cwd=REPO, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2, proc.stderr
    assert "0 < alpha < 1" in proc.stderr
    assert "no such file" not in proc.stderr
