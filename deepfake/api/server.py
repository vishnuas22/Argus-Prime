"""Argus API — FastAPI adapter serving the court to the web UI.

  POST /api/detect   multipart file -> verdict + per-module evidence
  GET  /api/history  recent verdicts (SQLite)
  GET  /api/health   court + artifact status
Static UI served from web/ at /.

Run: ./.venv/bin/python -m uvicorn deepfake.api.server:app --port 8420
"""
import json
import math
import shutil
import sqlite3
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "deepfake"))
sys.path.insert(0, str(WS / "deepfake" / "bench"))
sys.path.insert(0, str(WS / "deepfake" / "api"))
sys.path.insert(0, str(WS / "integrations" / "Argus_Master" / "backend"))

from verdict_integrity import (  # noqa: E402
    AlphaError,
    instrument_failures,
    suppress_verdict,
    validate_alpha,
)

import os
os.environ["PATH"] = f"{WS/'tools'/'bin'}:{os.environ['PATH']}"

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from urllib.parse import urlparse
import anyio

# The verdict ledger is MUTABLE state and must not live inside the (read-only)
# artifact bundle — a container mounts artifacts read-only, and SQLite cannot
# create its journal there. ARGUS_DB_PATH overrides; default keeps the historic
# location so existing deployments are unaffected.
DB = Path(os.environ.get("ARGUS_DB_PATH") or (WS / "artifacts" / "verdicts.db"))
STATIC = WS / "web"
MAX_UPLOAD = 100 * 1024 * 1024  # user ruling 2026-10-19: 413 above 100 MB (courts on faxed slabs; blocks zip-bombs/multi-GB bodies)

@asynccontextmanager
async def _lifespan(_app):
    # hop11: @app.on_event("startup") -> lifespan (audit P4 cosmetic; the
    # forward reference to init_court resolves at startup, after its def)
    init_court()
    log_event("startup", stacker=_state.get("stacker"),
              instruments=_state.get("total_instruments"))
    try:
        yield
    finally:
        # TASK-A6: graceful drain. Stop accepting, wait (bounded) for in-flight
        # adjudications, then let uvicorn exit. Without this, SIGTERM drops
        # in-flight work and a client cannot distinguish "no verdict" from
        # "still processing".
        from drain import drain_state
        d = drain_state()
        d.start_drain()
        summary = d.wait_for_drain()
        log_event("shutdown", **summary)
        if not summary["drained"]:
            print(
                f"[shutdown] abandoned {summary['abandoned']} in-flight "
                f"request(s) after {summary['waited_s']}s",
                file=sys.stderr, flush=True)


app = FastAPI(title="Argus Court", version="1.0", lifespan=_lifespan)
# CORS scoped to local origins by default (user ruling 2026-10-19 — "*" let any web
# page in the operator's browser POST + read verdicts cross-origin). Allow-list is
# env-overridable for legitimate cross-origin client integrations:
#   ARGUS_CORS_ORIGINS="https://client.example" uvicorn deepfake.api.server:app
_CORS = os.environ.get("ARGUS_CORS_ORIGINS",
                       "http://127.0.0.1:8420,http://localhost:8420").split(",")
app.add_middleware(CORSMiddleware, allow_origins=_CORS, allow_methods=["*"],
                   allow_headers=["*"])

@app.middleware("http")
async def _drain_middleware(request, call_next):
    """Reject new work with 503 once draining (TASK-A6).

    uvicorn stops accepting at the socket level, but requests already queued in
    the event loop can still arrive. Answering 503 with Retry-After is honest:
    the client learns the server is going away rather than hanging.
    """
    from drain import drain_state
    if request.url.path.startswith("/api/") and drain_state().draining:
        return JSONResponse(
            {"detail": "server is draining; retry after the restart"},
            status_code=503,
            headers={"Retry-After": "5"},
        )
    return await call_next(request)


@app.middleware("http")
async def _metrics_middleware(request, call_next):
    """Count every request by status and record latency (TASK-A4).

    Runs outermost so it also observes 4xx/5xx raised by dependencies (auth,
    rate limit) that never reach an endpoint body.
    """
    t0 = time.time()
    # TASK-A6: track in-flight work so shutdown can drain it.
    from drain import drain_state
    _d = drain_state()
    if not _d.begin():
        return JSONResponse(
            {"detail": "server is draining; retry after the restart"},
            status_code=503,
            headers={"Retry-After": "5"},
        )
    try:
        response = await call_next(request)
    except Exception:
        _metrics().record_request(
            modality="unknown",
            route=request.url.path,
            status=500,
            elapsed=time.time() - t0,
            abstained=False,
        )
        log_event("request_error", path=request.url.path, status=500,
                  elapsed_s=round(time.time() - t0, 4))
        raise
    finally:
        _d.end()
    elapsed = time.time() - t0
    # The endpoint body records the modality-specific sample (with abstention and
    # the real route). This middleware only fills the gap for requests that never
    # reached a body — auth/rate-limit 4xx, validation errors, unhandled 5xx —
    # so nothing is double-counted and error rates are still complete.
    if request.url.path.startswith("/api/") and not getattr(
            request.state, "argus_recorded", False):
        _metrics().record_request(
            modality="http",
            route=request.url.path,
            status=response.status_code,
            elapsed=elapsed,
            abstained=False,
        )
    return response


# F8 (hop7): cross-origin mutation reject — the court accepts mutators only from its
# own origin. POST lanes are gated; GET lanes (health/history) stay open.
# No Origin header => allow (curl, lane batteries and pinned probe suites all lack it).
# Origin "null" (file:// sandbox) or a netloc mismatch with Host => 403 JSON.
_MUTATION_PATHS = ("/api/detect", "/api/explain")

@app.middleware("http")
async def _origin_gate(request, call_next):
    if request.method == "POST" and request.url.path in _MUTATION_PATHS:
        origin = request.headers.get("origin")
        if origin is not None:
            o = urlparse(origin.strip())
            same = o.scheme == "http" and \
                   o.netloc.lower() == request.headers.get("host", "").lower()
            if not same:
                return JSONResponse({"detail": "cross-origin POST rejected"},
                                    status_code=403)
    return await call_next(request)

# F7 (hop7): vendored three.js/gsap + fonts serve same-origin (zero CDN call-outs).
app.mount("/vendor", StaticFiles(directory=STATIC / "vendor"), name="vendor")

_state = {}

# TASK-A4: zero-dependency metrics + structured logs.
# NOTE: named api_metrics (not metrics) because deepfake/bench/metrics.py already
# owns the `metrics` module name and bench precedes api on sys.path.
from api_metrics import log_event, metrics as _metrics  # noqa: E402

# Audit F2: the video lane's α bracket mutates a module global
# (argus_detect.USER_ALPHA); two concurrent video requests could interleave
# the bracket and cross-bind α. One lock serialises bracket + adjudication
# (ordering, never silence).
# hop11/FP-3: _VIDEO_ALPHA_LOCK retired — the α bracket it serialised is gone
# (form α is now a parameter threaded through detect_video; audit F2 closed at
# the root rather than guarded).

# hop9/FP-1: the court lanes are CPU-bound and ran ON the event loop (measured
# hop9: /api/health degraded 0.010s -> 11.8s during a k=8 image ramp — every
# endpoint frozen for the full adjudication). Court calls move to worker
# threads; CapacityLimiter(1) preserves the exact one-at-a-time serialization
# the loop used to provide, so all hop9-measured thread-safety properties hold
# while health/history/UI stay live. /api/explain gets its OWN gate: the VLM
# loads lazily (7s+ cold) and must never block a court adjudication.
_COURT_GATE = anyio.CapacityLimiter(1)
_EXPLAIN_GATE = anyio.CapacityLimiter(1)

# TASK-A1/A2: API-key auth + sliding-window rate limiting. Both default to
# permissive so a local dev run behaves exactly as before; production sets
# ARGUS_REQUIRE_AUTH=1 (+ keys) and ARGUS_RATE_LIMIT.
from fastapi import Depends  # noqa: E402  (kept local to the serve-path block)

from auth import (  # noqa: E402
    API_KEY_HEADER,
    _extract as _extract_api_key,
    require_key,
)
import ratelimit  # noqa: E402

_LIMITER = ratelimit.SlidingWindowLimiter(
    limit=ratelimit._parse_limit(os.environ.get(ratelimit._RATE_LIMIT_ENV, ""))[0],
    period=ratelimit._parse_limit(os.environ.get(ratelimit._RATE_LIMIT_ENV, ""))[1],
    burst=ratelimit._burst(),
)


def _rate_limit_or_429(request) -> None:
    """Reject the request with 429 when the caller is over its window.

    No-op when the configured capacity is unbounded (limit <= 0).
    """
    if _LIMITER.capacity <= 0:
        return
    key = None
    if request is not None:
        key = _extract_api_key(request, None)
    info = _LIMITER.check(ratelimit.client_key(request, key))
    if not info.allowed:
        raise HTTPException(
            status_code=429,
            detail=f"rate limit exceeded ({info.limit} per "
                   f"{int(_LIMITER.period)}s); retry in {info.retry_after:.1f}s",
            headers={"Retry-After": str(max(1, int(math.ceil(info.retry_after))))},
        )

# TASK-C1 calibration flag. OFF by default: when unset the court path is
# byte-identical to the pre-C1 behaviour. Turned on only after a calibrator has
# been fitted on train-split dumps (D-035) and a sealed restack has promoted it.
_CALIBRATION_ENV = "ARGUS_CALIBRATION"
_CALIBRATION_PATH_ENV = "ARGUS_CALIBRATION_ARTIFACT"


def calibration_enabled() -> bool:
    """True when the C1 calibration layer should be active."""
    return os.environ.get(_CALIBRATION_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def load_calibrator():
    """Load the fitted court calibrator, or None when disabled/unavailable.

    Fail-closed: a set flag with a missing artifact raises instead of silently
    serving uncalibrated scores under a flag that claims calibration is on.
    """
    if not calibration_enabled():
        return None
    import joblib
    from calibration import CourtCalibrator
    path = os.environ.get(_CALIBRATION_PATH_ENV, "").strip()
    if not path:
        raise SystemExit(
            f"{_CALIBRATION_ENV} is set but {_CALIBRATION_PATH_ENV} is empty; "
            "point it at a train-fitted calibrator artifact"
        )
    p = Path(path)
    if not p.exists():
        raise SystemExit(
            f"{_CALIBRATION_ENV} is set but calibrator artifact missing: {p}"
        )
    raw = joblib.load(p)
    if isinstance(raw, CourtCalibrator):
        return raw
    if isinstance(raw, dict):
        return CourtCalibrator.from_dict(raw)
    raise SystemExit(f"unrecognised calibrator artifact type: {type(raw).__name__}")


# TASK-S1 scaffold flag. OFF by default: when unset, run_court keeps the exact
# save/restore monkey-patch it has today. When ON, the ContextVar shim replaces
# the global swap, which is the precondition for raising CapacityLimiter(1).
_THREADSAFE_ALPHA_ENV = "ARGUS_THREADSAFE_ALPHA"


def threadsafe_alpha_enabled() -> bool:
    """True when the ContextVar α shim should replace the global monkey-patch."""
    return os.environ.get(_THREADSAFE_ALPHA_ENV, "").strip().lower() in (
        "1", "true", "yes", "on")


def install_threadsafe_alpha() -> bool:
    """Install the ContextVar α shim on the vendored fusion module (idempotent)."""
    import fusion
    from threadsafe import install_conformal_shim
    return install_conformal_shim(fusion)


_BOOT_SELFTEST_CACHE = {}


def _boot_selftest():
    """Prove every required image instrument is usable before serving.

    The pre-patch court could boot on a partial model cache and still commit a
    confident verdict. This runs the REAL image path once on deterministic
    noise; any non-benign instrument failure refuses startup.
    """
    from argus_detect import STACKER
    modules = _state.get("modules") or []
    try:
        mtime = STACKER.stat().st_mtime
    except OSError:
        mtime = None
    key = (str(STACKER), mtime, len(modules))
    cached = _BOOT_SELFTEST_CACHE.get(key)
    if cached is not None:
        return cached

    import numpy as np
    from PIL import Image
    from run_benchmark import run_image
    art = Path(tempfile.mkdtemp(prefix="argus_selftest_art_"))
    tmp = Path(tempfile.mkdtemp(prefix="argus_selftest_src_"))
    try:
        bundle = {STACKER.parent.name: {
            "clf": _state["clf"],
            "module_ids": _state.get("mids"),
            "feature_names": _state.get("feature_names"),
            "conflict_p99": _state.get("conflict_p99"),
            "alpha": _state.get("conformal_alpha"),
        }}
        arr = np.random.default_rng(0).integers(
            0, 256, (512, 512, 3), dtype=np.uint8)
        pil = Image.fromarray(arr, "RGB")
        row, _ = run_image(
            modules, _state["estimator"], pil, None, art, "boot_selftest",
            tmp, bundle, return_extras=True, enforce_integrity=True)
        failures = row.get("insufficient_evidence") or []
    except Exception as e:
        raise SystemExit(
            f"Argus cannot start: instrument self-test raised "
            f"{type(e).__name__}\n"
            f"  fix : python deepfake/bootstrap.py --verify\n"
            f"  dev : ARGUS_ALLOW_HF_DOWNLOAD=1 (populate the HF cache)"
        ) from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(art, ignore_errors=True)

    result = {"ok": not failures, "checked_at": time.time(),
              "failures": failures, "n_modules": len(modules)}
    if failures:
        detail = ", ".join(
            f"{f.get('module')} ({f.get('reason')})" for f in failures)
        raise SystemExit(
            f"Argus cannot start: instrument self-test failed: {detail}\n"
            f"  fix : python deepfake/bootstrap.py --verify\n"
            f"  dev : ARGUS_ALLOW_HF_DOWNLOAD=1 (populate the HF cache)"
        )
    _BOOT_SELFTEST_CACHE[key] = result
    return result


def init_court():
    """Preload stacker + channel modules once (meta-driven, matches CLI).

    The stacker path comes from argus_detect.STACKER — the wired court —
    never hardcoded (same lesson as the scoreboard p6v3 cache incident)."""
    import joblib
    from argus_detect import build_modules, STACKER
    from triage import DegradationEstimator
    # P0f: cache-first HF policy (argus_detect already applies it; repeat here
    # so a server started without importing the CLI is equally protected).
    from model_cache import apply_offline_policy
    apply_offline_policy()

    # TASK-A1: fail closed at boot when auth is required but unconfigured.
    import auth as _auth
    _auth.validate_config_or_die()

    # P0c fail-closed: a missing bundle is a bootstrap problem, not a crash. The
    # old bare joblib.load raised FileNotFoundError with no route to recovery.
    # Refuse to construct and name the exact file + the fix, BEFORE any module
    # build (repo law: fail closed, never degrade silently).
    if not STACKER.exists():
        raise SystemExit(
            f"Argus cannot start: image court bundle missing: {STACKER}\n"
            f"  artifacts root : {STACKER.parent.parent}\n"
            f"  fix            : python deepfake/bootstrap.py --verify\n"
            f"  override       : set ARGUS_ARTIFACTS_DIR to a bootstrapped bundle"
        )

    # Audit F13: sweep stale request tempdirs (>1 h = crash debris) at
    # startup — single-shot here, so nothing in-flight can be swept.
    troot = Path(tempfile.gettempdir())
    now_ts = time.time()
    for d in troot.glob("argus_*"):
        try:
            if d.is_dir() and now_ts - d.stat().st_mtime > 3600:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
    mids = None
    feature_names = None
    conflict_p99 = None
    _state["conformal_alpha"] = None
    meta = STACKER.parent / "stacker_meta.json"
    if meta.exists():
        meta_d = json.loads(meta.read_text())
        mids = meta_d.get("module_ids")
        feature_names = meta_d.get("feature_names")
        conflict_p99 = meta_d.get("conflict_p99")
        try:
            _state["conformal_alpha"] = validate_alpha(
                meta_d.get("conformal_alpha"),
                source="stacker_meta conformal_alpha")  # B3
        except AlphaError as e:
            raise SystemExit(f"[court] {e}") from None
    modules, ids = build_modules()
    _state["modules"] = modules
    _state["ids"] = ids
    _state["clf"] = joblib.load(STACKER)
    # TASK-C1: optional court-level calibration (flag-gated, default OFF).
    _state["calibrator"] = load_calibrator()
    # TASK-S1: optional ContextVar alpha shim (flag-gated, default OFF). When on,
    # run_court binds alpha via a contextvar instead of swapping the vendored
    # module global, which is the precondition for raising CapacityLimiter(1).
    _state["threadsafe_alpha"] = threadsafe_alpha_enabled()
    if _state["threadsafe_alpha"]:
        if not install_threadsafe_alpha():
            raise SystemExit(
                "ARGUS_THREADSAFE_ALPHA is set but fusion.conformal_set is "
                "missing; cannot install the contextvar shim"
            )
    _state["mids"] = mids or ids
    _state["feature_names"] = feature_names
    _state["conflict_p99"] = conflict_p99
    _state["estimator"] = DegradationEstimator()
    _state["instrument_readiness"] = _boot_selftest()
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS verdicts (
        id INTEGER PRIMARY KEY, ts REAL, filename TEXT, kind TEXT,
        p_fake REAL, abstained INTEGER, trust REAL, risk REAL,
        alpha REAL, modules_json TEXT, recovery_json TEXT)""")
    try:                          # Phase 3 (§5.3): additive column on old DBs
        con.execute("ALTER TABLE verdicts ADD COLUMN recovery_json TEXT")
    except sqlite3.OperationalError:
        pass
    # Audit F5: WAL + busy timeout — concurrent adjudications must never
    # surface "database is locked" as a silently-lost ledger row (D-046).
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA busy_timeout=5000")
    con.commit()
    con.close()


def run_court(pil, alpha=None, original_raw: bytes | None = None):
    """Full court pass; returns verdict dict with per-module detail."""
    if alpha is not None:
        alpha = validate_alpha(alpha, source="alpha")
    import functools
    import hashlib
    import io
    import fusion
    from base import ImageContext
    from fusion import fuse
    from stacker_judge import StackerJudge
    modules = _state["modules"]
    tmp = Path(tempfile.mkdtemp(prefix="argus_api_"))
    art = Path(tempfile.mkdtemp(prefix="argus_art_"))
    vid = hashlib.sha256(str(pil.size).encode()).hexdigest()[:12]
    buf = io.BytesIO()
    pil.save(buf, "PNG")
    raw = buf.getvalue()
    src = tmp / f"{vid}.png"
    src.write_bytes(raw)
    ctx = ImageContext(pil=pil.copy(), raw_bytes=raw,
                       sha256=hashlib.sha256(raw).hexdigest()[:16], fmt="png",
                       verdict_id=vid, artifact_dir=art, src_path=src,
                       original_raw=original_raw)
    try:
        d = _state["estimator"].estimate(ctx)
        outputs = [m.run(ctx, d) for m in modules]
        judge = StackerJudge(_state["clf"], d.evidence_capacity, _state["mids"],
                             feature_names=_state.get("feature_names"),
                             conflict_p99=_state.get("conflict_p99"))
        # TASK-C1: swap in the calibrated judge only when a calibrator was
        # loaded. With the flag off this is the same StackerJudge as before.
        calibrator = _state.get("calibrator")
        if calibrator is not None:
            from calibrated_judge import CalibratedStackerJudge
            judge = CalibratedStackerJudge(
                _state["clf"], d.evidence_capacity, _state["mids"],
                feature_names=_state.get("feature_names"),
                conflict_p99=_state.get("conflict_p99"),
                calibrator=calibrator)
        detail = []
        for mo in outputs:
            if getattr(mo, "unavailable_reason", None):
                continue
            claim = ""
            if mo.artifacts:
                claim = mo.artifacts[0].checkable_claim or mo.artifacts[0].description
            detail.append({"id": mo.module_id, "evidence": mo.evidence_score,
                           "reliability": mo.reliability_score,
                           "direction": mo.verdict_direction,
                           "confidence": mo.confidence_score, "claim": claim})
        # B3/D-039 + audit F3: BOTH α bindings under ONE save/restore umbrella —
        # the operator form α wins; else the stacker meta α binds for THIS fuse
        # call; module state is restored before returning either way (no
        # operator-α pin, no partial-chain growth, no cross-request residue)
        #
        # TASK-S1: when ARGUS_THREADSAFE_ALPHA is on, the same binding is done
        # through a contextvar (threadsafe.alpha_scope) instead of swapping the
        # vendored module global. Semantics are identical; the difference is that
        # concurrent requests no longer race on shared state. Default OFF keeps
        # the historical monkey-patch so this scaffold changes nothing.
        bind_alpha = None if alpha is not None else _state.get("conformal_alpha")
        # The effective operating point: operator form α wins, else the stacker
        # meta α. (bind_alpha is None when the operator supplied one, so it
        # cannot be used directly as the effective value.)
        effective_alpha = alpha if alpha is not None else bind_alpha
        if _state.get("threadsafe_alpha"):
            from threadsafe import alpha_scope
            with alpha_scope(effective_alpha):
                core, *_ = fuse(outputs, d, judge=judge)
        else:
            prev_conformal = None
            if effective_alpha is not None:
                prev_conformal = fusion.conformal_set
                fusion.conformal_set = functools.partial(
                    prev_conformal, alpha=effective_alpha)
            try:
                core, *_ = fuse(outputs, d, judge=judge)
            finally:
                if prev_conformal is not None:
                    fusion.conformal_set = prev_conformal
    finally:
        # Audit F4: tempdirs are swept even when a court exception aborts the
        # pass (previously only the straight-through path cleaned up)
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(art, ignore_errors=True)
    from argus_detect import STACKER
    from fusion import conflict_metric, gate
    survivors, _unavailable = gate(outputs, d)
    # S1 correctness fix (D-115): the vendored fusion.py stamps ConformalInfo
    # with the module constant CONFORMAL_ALPHA (0.10) regardless of the alpha
    # actually bound for this request. Correct it harness-side so the reported
    # value matches the operating point that produced the decision. The vendored
    # file is never edited (D-009).
    if effective_alpha is not None:
        try:
            core.conformal.alpha = float(effective_alpha)
        except (AttributeError, TypeError, ValueError):
            pass
    failures = instrument_failures(outputs, _state.get("mids") or [])
    core = suppress_verdict(core, failures)
    verdict = {"p_fake_fused": round(1.0 - core.probabilities["camera_original"], 4),
               "abstained": bool(core.abstained), "trust": core.trust_score,
               "risk": core.risk_score, "hypotheses": core.hypothesis_set,
               "out_of_conflict": bool(getattr(judge, "out_of_conflict", False)),
               "insufficient_evidence": failures,
               "verdict_suppressed": bool(failures),
               "modules": detail}
    _state["last_insufficient_evidence"] = failures
    _state["last_court_at"] = time.time()
    # Phase 3 recovery ladder (§5.3): flagged layer; extras already in scope.
    # Top-level verdict fields are NEVER mutated (C-MECHB) — recovery rides
    # alongside as verdict["recovery"]; needs_review stays a flagged HTTP 200.
    extras = {"outputs": outputs, "d": d, "survivors": survivors, "core": core,
              "judge": judge, "k": conflict_metric(survivors), "pil": pil,
              "modules": modules, "estimator": _state["estimator"],
              "original_raw": original_raw, "enforce_integrity": True,
              "stacker_clfs": {STACKER.parent.name: {
                  "clf": _state["clf"], "module_ids": _state["mids"],
                  "feature_names": _state.get("feature_names"),
                  "conflict_p99": _state.get("conflict_p99"),
                  # B3 / S1 (D-115): R1 rescores at the court's operating point.
                  # This must be the EFFECTIVE alpha — the operator form alpha
                  # when supplied, else the stacker meta alpha. It previously
                  # reported None whenever a form alpha was given, which made R2
                  # fall back to the vendored 0.10 instead of the requested α.
                  "alpha": effective_alpha}}}
    import recovery as recovery_mod
    verdict["recovery"] = recovery_mod.run("image", verdict, extras)
    # TASK-C1 layer 5: risk curve. A single request carries one score, so the
    # curve is the decision-theoretic view of THAT score under explicit costs —
    # it tells a consumer how the verdict moves with the cost ratio instead of
    # hiding a fixed threshold. Scope-labelled (D-037). Additive: absent when
    # calibration is off, so the response shape is unchanged by default.
    if _state.get("calibrator") is not None:
        try:
            from calibration import risk_curve
            p_syn = float(core.probabilities["ai_generated"]) + \
                float(core.probabilities["manipulated"])
            curve = risk_curve(
                [p_syn, p_syn],
                [1, 0],
                thresholds=[round(p_syn * f, 6) for f in
                            (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)],
            )
            verdict["risk_curve"] = {
                "scope": "single-request",
                "p_syn": round(p_syn, 4),
                "points": curve,
            }
        except Exception:
            verdict["risk_curve"] = None
    return verdict


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/backdrop.jpg")
def backdrop():
    p = STATIC / "backdrop_opt.jpg"
    if not p.exists():
        p = STATIC / "backdrop.jpg"
    if p.exists():
        return FileResponse(p, media_type="image/jpeg")
    raise HTTPException(404, "Backdrop not found")


@app.get("/api/health")
def health():
    from argus_detect import AUDIO_PROBE, STACKER, VIDEO_STACKER
    out = {"status": "ok", "channels": _state.get("ids", []),
           "stacker": "artifacts/" + STACKER.parent.name,
           "n_modules": len(_state.get("modules", []))}
    # TASK-A6: report the drain transition so an orchestrator sees
    # "draining" rather than a hard failure during rollout.
    draining = False
    try:
        from drain import drain_state
        _d = drain_state()
        draining = _d.draining
        out["drain"] = {"draining": _d.draining, "inflight": _d.inflight,
                        "timeout_s": _d.timeout}
    except Exception:
        out["drain"] = {"draining": False, "inflight": 0, "timeout_s": 0}
    # Modality breakdown (2026-11-08 audit correction): the court is NOT
    # "11 channels" — it is 11 image instruments + 5 video + 3 audio. All
    # builds derive from the deployed pointers at request time (never a
    # hardcoded tag: the p6v3/p6v5 cache incidents). The video human tag is
    # p6vid_v4e while the artifact directory remains artifacts/p6vid_v4.
    modalities = {
        "image": {"build": STACKER.parent.name,
                  "artifact": "artifacts/" + STACKER.parent.name,
                  "instruments": len(_state.get("modules", []))},
        "video": {"build": "p6vid_v4e",
                  "artifact": "artifacts/" + VIDEO_STACKER.parent.name,
                  "instruments": 5},
        "audio": {"build": AUDIO_PROBE.parent.name,
                  "artifact": "artifacts/" + AUDIO_PROBE.parent.name,
                  "instruments": 3},
    }
    out["modalities"] = modalities
    out["total_instruments"] = sum(m["instruments"]
                                   for m in modalities.values())
    # B3 transparency: the stacker's own conformal alpha (what the court binds
    # when a request supplies no explicit alpha)
    out["conformal_alpha"] = _state.get("conformal_alpha")
    # TASK-A1/A2: auth + rate-limit configuration (D-037 scope labels).
    try:
        import auth as _auth
        out["auth"] = _auth.config_status()
    except Exception:
        out["auth"] = {"required": False, "keys_configured": 0, "source": "env"}
    try:
        out["rate_limit"] = ratelimit.config_status()
    except Exception:
        out["rate_limit"] = {"limit": 0, "period_s": 0, "store": "in-process"}
    # TASK-C1 transparency: report whether calibration is active AND the scope
    # label of the fitted cohort (D-037 — no number without a scope label).
    _cal = _state.get("calibrator")
    out["calibration"] = {
        "enabled": _cal is not None,
        "scope": getattr(getattr(_cal, "config", None), "scope", None),
        "method": getattr(getattr(_cal, "config", None), "method", None),
    }
    # hop11/FP-6a: ledger row counter — log_verdict failure is SILENT by design
    # (detect L~386 try/except), so external row accounting is the only
    # row-loss detector; surface it where operators already look.
    try:
        _hcon = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=2)
        out["ledger_rows"] = _hcon.execute(
            "SELECT count(*) FROM verdicts").fetchone()[0]
        _hcon.close()
    except Exception as e:
        out["ledger_rows_error"] = str(e)[:80]
    # Scope-labeled benchmark snapshot (D-037 arc): every number carries its
    # measurement scope — operators must never quote a number without it.
    bm_path = WS / "artifacts" / "benchmarks.json"
    if bm_path.exists():
        try:
            out["benchmarks"] = json.loads(bm_path.read_text())
        except Exception as e:
            out["benchmarks_error"] = str(e)[:120]
    required = list(_state.get("mids") or _state.get("ids") or [])
    configured = list(_state.get("ids") or [])
    missing = [m for m in required if m not in configured]
    boot = _state.get("instrument_readiness") or {}
    last_failures = _state.get("last_insufficient_evidence") or []
    ready = not missing and bool(boot.get("ok")) and not last_failures
    out["ready"] = ready
    out["readiness"] = {
        "scope": "boot+last-verdict",
        "required_modules": required,
        "configured_modules": configured,
        "missing_modules": missing,
        "boot_check": boot,
        "last_verdict_failures": last_failures,
    }
    out["status"] = "draining" if draining else ("ok" if ready else "degraded")
    return out


def _bench_scope(kind: str) -> dict:
    """Per-verdict measurement-scope metadata, read verbatim from
    artifacts/benchmarks.json (D-037 arc: no number without its scope).

    Returns kind/source/as_of/status/claims; on read/parse failure the same
    shape with null as_of/status, empty claims and a short error string."""
    try:
        data = json.loads((WS / "artifacts" / "benchmarks.json").read_text())
        sec = data.get(kind) or {}
        return {"kind": kind, "source": "artifacts/benchmarks.json",
                "as_of": data.get("as_of"), "status": sec.get("status"),
                "claims": [{"scope": k, "claim": v["claim"]}
                           for k, v in sec.items()
                           if k.startswith("scope_") and isinstance(v, dict)
                           and v.get("claim")]}
    except Exception as e:
        return {"kind": kind, "source": "artifacts/benchmarks.json",
                "as_of": None, "status": None, "claims": [],
                "error": str(e)[:120]}


@app.get("/metrics")
def metrics_endpoint():
    """Prometheus text exposition (TASK-A4).

    Unauthenticated by design so a scraper does not need an API key. Labels are
    restricted to modality/route/status — never filenames or user data.
    """
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(_metrics().render_prometheus(),
                             media_type="text/plain; version=0.0.4")


@app.get("/api/history", dependencies=[Depends(require_key)])
def history(request: Request, limit: int = 30):
    # hop9/FP-2: clamp 1..200 (audit P4: the raw value hit SQLite LIMIT, where a
    # negative limit returns ALL rows — unbounded dump on one request)
    limit = max(1, min(limit, 200))
    # TASK-A2: history is the data-exposure surface; rate-limit it per caller
    # (key when present, else client IP) so one noisy client cannot starve others.
    _rate_limit_or_429(request)
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT * FROM verdicts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    con.close()
    out = []
    for r in rows:
        d = dict(r) | {"modules": json.loads(r["modules_json"])}
        try:                       # Phase 3 (§5.3): merge recovery back
            d["recovery"] = json.loads(r["recovery_json"]) if r["recovery_json"] else None
        except (KeyError, TypeError, json.JSONDecodeError):
            d["recovery"] = None
        out.append(d)
    return out


def log_verdict(filename, kind, v, alpha):
    con = sqlite3.connect(DB)
    con.execute("INSERT INTO verdicts (ts, filename, kind, p_fake, abstained, trust, risk, alpha, modules_json, recovery_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (time.time(), filename, kind, v["p_fake_fused"], int(v["abstained"]),
                 v["trust"], v["risk"], alpha, json.dumps(v["modules"]),
                 json.dumps(v.get("recovery") or {})))
    con.commit()
    con.close()


@app.post("/api/detect", dependencies=[Depends(require_key)])
async def detect(request: Request, file: UploadFile = File(...), alpha: float = Form(None)):
    _rate_limit_or_429(request)
    try:
        alpha = validate_alpha(alpha, source="alpha")
    except AlphaError as e:
        raise HTTPException(422, str(e)) from None
    # Audit F6: refuse oversized BODIES before multipart buffering — a GB-scale
    # POST would spool entirely to disk before the parsed part-size check could
    # act. Slack covers multipart framing overhead.
    _cl = request.headers.get("content-length", "")
    if _cl.isdigit() and int(_cl) > MAX_UPLOAD + (1 << 20):
        raise HTTPException(413, "file too large (100 MB court cap)")
    ext = Path(file.filename or "").suffix.lower()
    if getattr(file, "size", None) and file.size > MAX_UPLOAD:
        raise HTTPException(413, "file too large (100 MB court cap)")
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    tmp = Path(tempfile.mkdtemp(prefix="argus_up_")) / f"f{ext}"
    tmp.write_bytes(data)
    t0 = time.time()
    try:
        if ext in IMAGE_EXTS:
            from PIL import Image
            from argus_detect import detect_image
            try:
                pil = Image.open(tmp)
                pil.load()
            except Exception as e:
                # uploaded bytes are not a decodable image (truncated/corrupt):
                # 400 with clean body — never a raw 500 (release hardening 2026-10-19)
                raise HTTPException(400, f"unparseable image ({type(e).__name__})")
            v = await anyio.to_thread.run_sync(
                lambda: run_court(pil.convert("RGB"), alpha, original_raw=data),
                limiter=_COURT_GATE)
            kind = "image"
        elif ext in AUDIO_EXTS:
            # W3 wiring (ruled W2-(ii) accept-list): undecodable containers fail
            # CLOSED with the measured reason (W2 decoder table 2026-10-19:
            # ogg-vorbis not decodable by this libsndfile build) — 415 with
            # actionable copy, not a generic 400.
            try:
                import soundfile as _sf
                _sf.info(tmp)
            except Exception as e:
                raise HTTPException(415, (
                    "AUDIO FORMAT NOT DECODABLE BY THIS COURT — re-encode to "
                    "wav, flac, mp3, or ogg (libsndfile cannot open this "
                    f"container; measured undecodable: aac/m4a; {type(e).__name__})"))
            from argus_detect import detect_audio
            a = await anyio.to_thread.run_sync(lambda: detect_audio(tmp),
                                               limiter=_COURT_GATE)
            kind = "audio"
            # D-035: coverage gate — off-manifold audio abstains, never votes.
            # W3 wiring: a sub-2s score is a padding artifact (W2 padprobe) —
            # the court does not vote on it either; the D-035 posture applies.
            # The Phase-3 recovery layer (attached by detect_audio) carries the
            # operative numbers when triggered (§5.3, C-MECHB).
            short = bool(a.get("short_upload"))
            ooc = bool(a.get("out_of_coverage")) or short
            v = {"p_fake_fused": a["p_fake_audio_mean"],
                 "abstained": ooc,
                 "trust": 0.7 if not ooc else 0.2,
                 "risk": 0.9 if ooc else 0.0,
                 "modules": [],
                 "audio": {k: v2 for k, v2 in a.items() if k != "per_segment"},
                 "recovery": a.get("recovery")}
            # W3 wiring: the ruled accept-list flags lossy sources; the reason
            # rides to the UI's existing Degraded meta cell.
            v["confidence_degraded"] = bool(a.get("confidence_degraded"))
            if a.get("degraded_reason"):
                v["degraded_reason"] = a["degraded_reason"]
        elif ext in VIDEO_EXTS:
            from argus_detect import detect_video
            # hop11/FP-3: form α threads through detect_video -> _route_image_court
            # -> _image_stacker_clfs, so the D-039 "form α wins on every sub-route"
            # law now holds by PARAMETER instead of by mutating the module global.
            # The former _VIDEO_ALPHA_LOCK bracket is retired (audit F2 closed at
            # the root). Frame budget 5 for the API path by decision #4; the call
            # runs on a worker thread (hop9/FP-1) — the loop stays live.
            v = await anyio.to_thread.run_sync(
                lambda: detect_video(tmp, 5, alpha=alpha), limiter=_COURT_GATE)
            kind = "video"
            # honesty fields (Phase 5): trust/risk/route come from detect_video —
            # never hardcoded here (D-035 lesson: hardcoded trust is silent
            # overconfidence)
            v.setdefault("route", "video_face")
            v.setdefault("confidence_degraded", False)
            v.setdefault("out_of_conflict", False)
            v.setdefault("abstained", False)
            v.setdefault("stacker", None)
            v.setdefault("modules", [])
        else:
            raise HTTPException(400, f"unsupported type {ext}")
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)
    from argus_detect import STACKER
    v.update({"kind": kind, "filename": file.filename,
              "elapsed_s": round(time.time() - t0, 2), "alpha": alpha})
    # Scope metadata on every verdict (2026-11-08 audit correction): API
    # consumers previously saw bare numbers while the honesty scope lived in
    # the UI only (patterns.md 2026-10-20). Sourced verbatim from benchmarks.json.
    v["scope"] = _bench_scope(kind)
    # Audit F2 (2026-11-06): unify surfaces. The UI dials the recovery-
    # adjudicated p (web/index.html reads rec.verdict.p_fake_fused) while the
    # API previously exposed only the raw p — divergent numbers on the same
    # case with no explicit bridge. Both numbers are now first-class on the
    # API response; the UI notes already print "original → adjudicated".
    _rec = v.get("recovery") or {}
    _rvp = (_rec.get("verdict") or {}).get("p_fake_fused") \
        if _rec.get("outcome") == "recovered" else None
    v["p_fake_adjudicated"] = _rvp if isinstance(_rvp, (int, float)) else None
    v["adjudicated"] = isinstance(_rvp, (int, float))
    if kind == "video":
        v.setdefault("stacker", None)     # the VIDEO stacker, not the image court's
    else:
        v["stacker"] = STACKER.parent.name
    v.setdefault("out_of_conflict", False)
    # TASK-A4: record latency + abstention for this adjudication.
    try:
        _metrics().record_request(
            modality=kind,
            route=str(v.get("route") or "image_court"),
            status=200,
            elapsed=float(v.get("elapsed_s") or 0.0),
            abstained=bool(v.get("abstained")),
        )
        log_event("detect", kind=kind, route=v.get("route"),
                  p_fake=v.get("p_fake_fused"), abstained=v.get("abstained"),
                  alpha=v.get("alpha"), elapsed_s=v.get("elapsed_s"))
        # tell the middleware this request was already counted
        request.state.argus_recorded = True
    except Exception:
        pass
    try:
        log_verdict(file.filename, kind, v, alpha)
    except Exception as e:
        print(f"[log_verdict] failed: {e}")
    return v


@app.post("/api/explain", dependencies=[Depends(require_key)])
async def explain(request: Request, file: UploadFile = File(...)):
    """Layer-1 explanation engine: neutral VLM narration of an image (D-031).

    Not evidence — the court never sees this. Human-readable observations
    attached to an already-rendered verdict. Cached by image hash."""
    _rate_limit_or_429(request)
    # Audit F6: same early body-cap precheck as /api/detect.
    _cl = request.headers.get("content-length", "")
    if _cl.isdigit() and int(_cl) > MAX_UPLOAD + (1 << 20):
        raise HTTPException(413, "file too large (100 MB cap)")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in IMAGE_EXTS:
        raise HTTPException(400, "explain supports images only")
    if getattr(file, "size", None) and file.size > MAX_UPLOAD:
        raise HTTPException(413, "file too large (100 MB cap)")
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    tmp = Path(tempfile.mkdtemp(prefix="argus_ex_")) / f"f{ext}"
    tmp.write_bytes(data)
    try:
        from PIL import Image
        from vlm_explain import explain_image
        pil = Image.open(tmp)
        pil.load()
        return await anyio.to_thread.run_sync(
            lambda: explain_image(pil.convert("RGB"), save_path=tmp),
            limiter=_EXPLAIN_GATE)
    except Exception as e:
        # 500 stays, but the detail is server-log only (user ruling 2026-10-19:
        # raw exception text never leaks to clients); court /api/detect paths
        # keep full detail by design — only this analyst layer is sanitized.
        print(f"[explain] {type(e).__name__}: {e}", file=sys.stderr)
        raise HTTPException(500, "analyst report unavailable (server log holds the detail)")
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)

