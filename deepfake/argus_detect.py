"""argus-detect: unified multi-sense deepfake verdict CLI.

Routes any media file through the right senses:
  image  -> Argus_Master evidence court + learned AIGC probe + face head (+ stacker fusion)
  video  -> sampled-frame face head + temporal dispersion + XLS-R audio (ffmpeg)
  audio  -> frozen XLS-R voice-clone probe

Usage:
  .venv/bin/python deepfake/argus_detect.py <file> [--frames 12] [--json]
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

# P0f: cache-first HF policy. Without this, a fresh clone/container tries to
# download wav2vec2/CLIP/DINOv2 at first use and huggingface_hub retries with
# backoff for minutes before failing (measured: CLI hung >6 min in the A3
# container where the API path took 13 s). Set ARGUS_ALLOW_HF_DOWNLOAD=1 to opt
# back into downloads on a networked machine.
from model_cache import apply_offline_policy
apply_offline_policy()

WS = Path(os.environ.get("ARGUS_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(WS / "deepfake" / "bench"))
sys.path.insert(0, str(WS / "integrations" / "Argus_Master" / "backend"))
# Source code travels with this file even when ARGUS_ROOT relocates artifacts.
_SOURCE_BENCH = Path(__file__).resolve().parent / "bench"
if str(_SOURCE_BENCH) not in sys.path:
    sys.path.insert(0, str(_SOURCE_BENCH))

from verdict_integrity import AlphaError, validate_alpha  # noqa: E402

# P0b config seam: every artifact pointer resolves through ARGUS_ARTIFACTS_DIR so
# a fresh clone can boot off a bootstrapped bundle (`python deepfake/bootstrap.py`)
# without editing source. Default is the repo-relative layout — byte-identical to
# the pre-P0b behaviour on the dev Mac. Fail-closed contracts are unchanged: a
# missing bundle still raises, now with a bootstrap instruction (see init_court).
ARTIFACTS_DIR = Path(os.environ.get("ARGUS_ARTIFACTS_DIR") or WS / "artifacts")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

STACKER = ARTIFACTS_DIR / "p6v11" / "stacker.joblib"
# p6v11 = P4.7 B2 candidate + B3 train-only conformal recalibration.
# Promoted 2026-10-18 under user-authorized waiver (artifacts/p6v11/WAIVER.md):
# HOLD verdict fail-closed (AUC 7/13, B4 parity 8/13) — user accepted measured
# residuals: mj -0.0169, flux -0.0391, shards -0.0101..-0.0371 (family cost of
# the 7-shard diet drop), core-domain abstention rise aigc 0.265 / cdf 0.54 /
# ffpp 0.635 (single global train-only recalibration cannot cross-domain
# restore parity, D-051). Adopted for the flux2 coverage gain +0.1725
# (0.7712 -> 0.9436) with parity PASS. Candidate stacker sha256 identical to
# AB2's candidate (retrain determinism at file level, control AB3 13/13).
# Video stacker (Phase 5b, promoted p6vid_v2 under a documented user-authorized
# Face2Face per-method waiver — artifacts/p6vid_v2/WAIVER.md; gates:
# FF++ 0.9016/LOMO 4-of-4/Celeb-DF 0.9411, F2F 0.8760 vs 0.88 bar). Loaded
# ONLY if the file exists — a missing bundle means detect_video serves the
# documented naive fallback with stacker=null.
VIDEO_STACKER = ARTIFACTS_DIR / "p6vid_v4" / "stacker.joblib"
AUDIO_PROBE = ARTIFACTS_DIR / "p4" / "audio_probe.joblib"

# B3 conformal-alpha precedence state: an explicitly requested operator alpha
# for THIS process (CLI --alpha; server form α sets/brackets it around the
# faceless-video route). When set, the deployed stacker's meta
# conformal_alpha must never override it (D-028/D-039).
USER_ALPHA = None


def build_modules():
    """Module set derived from the deployed stacker's meta (feature-space
    contract); falls back to every registered channel when no stacker exists."""
    from registry import get_modules
    from channels import CORE_IDS, OPTIONAL_CHANNELS, build as build_channels
    import json
    ids = None
    if STACKER.exists():
        meta_p = STACKER.with_name("stacker_meta.json")
        if meta_p.exists():
            ids = json.loads(meta_p.read_text()).get("module_ids")
    if ids is None:
        modules, ids = [], CORE_IDS + list(build_channels("all")[1])
        core = {m.module_id: m for m in get_modules(force_reload=True)}
        modules = [core[i] for i in CORE_IDS if i in core]
        opt, opt_ids = build_channels(",".join(i for i in ids if i in OPTIONAL_CHANNELS))
        modules += opt
        ids = CORE_IDS + opt_ids
        return modules, ids
    core = {m.module_id: m for m in get_modules(force_reload=True)}
    modules = [core[i] for i in ids if i in core]
    opt_ids = [i for i in ids if i in OPTIONAL_CHANNELS]
    opt, _ = build_channels(",".join(opt_ids))
    modules += opt
    return modules, ids


def detect_image(pil, stacker_clfs=None, original_raw: bytes | None = None):
    from base import ImageContext
    from triage import DegradationEstimator
    from fusion import fuse
    from run_benchmark import run_image
    modules, mids = build_modules()
    estimator = DegradationEstimator()
    tmp = Path(tempfile.mkdtemp(prefix="argus_detect_"))
    art = Path(tempfile.mkdtemp(prefix="argus_art_"))
    vid = hashlib.sha256(str(pil.size).encode()).hexdigest()[:12]
    row, extras = run_image(modules, estimator, pil, None, art, vid, tmp, stacker_clfs,
                            original_raw=original_raw, return_extras=True,
                            enforce_integrity=True)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(art, ignore_errors=True)
    module_scores = {m: row.get(m) for m in mids if row.get(m) is not None}
    result = {
        "p_fake_fused": round(1.0 - row["p_real"], 4),
        "abstained": row["abstained"],
        "trust": row["trust"],
        "risk": row["risk"],
        "out_of_conflict": bool(row.get("out_of_conflict", False)),
        "module_evidence": {k: round(-v, 4) for k, v in module_scores.items()},
        "insufficient_evidence": row.get("insufficient_evidence") or [],
        "verdict_suppressed": bool(row.get("verdict_suppressed", False)),
    }
    # Phase 3 recovery ladder — flagged layer only (C-MECHB: top-level
    # p_fake_fused/abstained/trust/risk are never overwritten; §5.2)
    extras.update({"pil": pil, "modules": modules, "estimator": estimator,
                   "stacker_clfs": stacker_clfs or {},
                   "original_raw": original_raw,
                   "enforce_integrity": True})
    import recovery as recovery_mod
    result["recovery"] = recovery_mod.run("image", result, extras)
    return result


def _image_stacker_clfs(alpha: float | None = None) -> dict:
    """The image court's stacker bundle — ONE construction for CLI image calls
    and for the no-face video route, so a faceless video sees the same court
    the image CLI shows (not a stacker-less degraded variant).

    hop11/FP-3: alpha precedence is explicit-per-call (server form α threaded
    through detect_video) > CLI USER_ALPHA global > stacker meta conformal."""
    if not STACKER.exists():
        return {}
    import joblib
    meta_p = STACKER.with_name("stacker_meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    eff = alpha if alpha is not None else USER_ALPHA
    if eff is not None:
        validate_alpha(eff, source="alpha")
    meta_alpha = meta.get("conformal_alpha")
    if meta_alpha is not None:
        meta_alpha = validate_alpha(
            meta_alpha, source="stacker_meta conformal_alpha")
    return {STACKER.parent.name: {
        "clf": joblib.load(STACKER),
        "module_ids": meta.get("module_ids"),
        "feature_names": meta.get("feature_names"),
        "conflict_p99": meta.get("conflict_p99"),
        # B3: the bundle carries the stacker's own conformal alpha; an
        # explicit user alpha anywhere in this process wins over it
        "alpha": None if eff is not None else meta_alpha}}


def _route_image_court(path: Path, k: int = 4, alpha: float | None = None) -> dict:
    """No-face route: whole-frame image court on k evenly-sampled frames.

    Rationale: whole-frame AIGC detection is the honest answer for faceless
    video (T2V, scenes, screen recordings). Confidence is DEGRADED because a
    single-frame court on a video frame carries no temporal evidence; trust
    and risk are hard-capped (<=0.4 / >=0.6). Median over >=2 scored frames,
    else the route abstains outright."""
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    idxs = np.linspace(0, max(total - 1, 1), k, dtype=int)
    stacker_clfs = _image_stacker_clfs(alpha)
    per_frame = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:                       # frame-level isolation: one bad frame ≠ route failure
            per_frame.append(detect_image(Image.fromarray(rgb), stacker_clfs))
        except Exception as e:
            print(f"[image_court] frame {fi} failed: {e}", file=sys.stderr)
    cap.release()
    scored = [p for p in per_frame
              if p.get("p_fake_fused") is not None and not p.get("abstained")]
    if len(scored) >= 2:
        med = round(float(np.median([p["p_fake_fused"] for p in scored])), 4)
        trust = min(0.4, float(np.median([p["trust"] for p in scored])))
        risk = max(0.6, float(np.median([p["risk"] for p in scored])))
        abstained = False
    else:
        med, trust, risk, abstained = None, 0.3, 0.8, True
    return {"route": "image_court", "confidence_degraded": True,
            "frames_court": len(per_frame), "frames_scored": len(scored),
            "per_frame": [{"p_fake_fused": p.get("p_fake_fused"),
                           "abstained": p.get("abstained")} for p in per_frame],
            "p_fake_fused": med, "p_fake_video_combined": None,
            "abstained": abstained, "trust": trust, "risk": risk}


_VID_STACKER_CACHE = {"loaded": False, "clf": None, "embedder": None,
                      "names": None}
# S1 (D-115): guards the double-checked load above. Harmless under the current
# CapacityLimiter(1) serialisation; required once fan-out lands.
_VID_STACKER_LOCK = threading.Lock()


def _load_video_stacker():
    """Load the promoted video stacker and pin its embedder — fail closed.

    Serve-contract asserts (D-040 skew class), same spirit as the image side
    (stacker_judge.py:20 refuses a stacker without its module_ids):
      - stacker_meta.json must exist and its feature_names must equal
        video_features.FEATURE_NAMES — otherwise the deployed model would be
        scored in a feature space it was never trained in;
      - drift_calibration.json must exist beside the stacker — without it
        drift_spikes silently zeros while the trained model expects calibrated
        spike counts.
    The embedder used at dump/train time MUST be the serve-time embedder —
    identity clustering and drift features are embedder-dependent; the choice
    is recorded in stacker_meta.json.

    S1 correctness fix (D-115): the loaded flag used to be set BEFORE the
    load, so a failure inside joblib.load (or any of the fail-closed asserts)
    left loaded=True with clf=None — every later call then silently returned
    None instead of surfacing the error (fail-open). The flag is now set only
    after a successful load, and a lock makes the double-checked load safe
    under the future concurrent serve path (audit C-9).
    """
    if not _VID_STACKER_CACHE["loaded"]:
        with _VID_STACKER_LOCK:
            if not _VID_STACKER_CACHE["loaded"]:
                _load_video_stacker_locked()
    return _VID_STACKER_CACHE["clf"]


def _load_video_stacker_locked():
    """Load the video stacker. Caller must hold ``_VID_STACKER_LOCK``.

    Sets ``loaded`` only after a fully successful load so a failure can never be
    mistaken for success on a later call.
    """
    if VIDEO_STACKER.exists():
        import joblib
        meta_p = VIDEO_STACKER.with_name("stacker_meta.json")
        if not meta_p.exists():
            raise SystemExit(
                f"[video_stacker] {VIDEO_STACKER} exists but {meta_p} is "
                f"missing — feature-space contract unverifiable; refusing "
                f"to serve (fail closed)")
        meta = json.loads(meta_p.read_text())
        from video_features import FEATURE_NAMES
        if meta.get("feature_names") != FEATURE_NAMES:
            raise SystemExit(
                f"[video_stacker] stacker_meta.feature_names != "
                f"FEATURE_NAMES — the deployed video stacker was trained in "
                f"a different feature space (D-040 skew class); refusing to "
                f"serve (fail closed)")
        cal_p = VIDEO_STACKER.parent / "drift_calibration.json"
        if not cal_p.exists():
            raise SystemExit(
                f"[video_stacker] {VIDEO_STACKER} exists but "
                f"{cal_p} is missing — drift_spikes would silently zero "
                f"while the trained model expects calibrated spikes "
                f"(D-040); refusing to serve (fail closed)")
        # W-AV (D-076): an AV-capable stacker (38-feature space) REQUIRES
        # its coverage calibration beside the bundle — without it every
        # row would serve in_coverage=0, a systematic skew the model was
        # never trained to see (D-040 class). Fail closed, same law.
        if "avs_present" in (meta.get("feature_names") or []):
            av_p = VIDEO_STACKER.parent / "av_calibration.json"
            if not av_p.exists():
                raise SystemExit(
                    f"[video_stacker] {VIDEO_STACKER} is AV-capable but "
                    f"{av_p} is missing — avs_in_coverage would silently "
                    f"zero (D-040 skew class); refusing to serve "
                    f"(fail closed)")
        clf = joblib.load(VIDEO_STACKER)
        names = meta.get("feature_names")
        embedder = None
        try:
            emb = meta.get("embedder")
            if emb in ("sface", "arcface"):
                from video_face_track import EMBEDDER_NAME, set_embedder
                if emb != EMBEDDER_NAME:
                    set_embedder(emb)
                embedder = emb
        except Exception as e:
            print(f"[video_stacker] embedder meta read failed: {e}",
                  file=sys.stderr)
        # Publish only after every component succeeded.
        _VID_STACKER_CACHE["clf"] = clf
        _VID_STACKER_CACHE["names"] = names
        _VID_STACKER_CACHE["embedder"] = embedder
        _VID_STACKER_CACHE["loaded"] = True


def _video_scored(p, vis):
    """A video verdict needs both a numeric score and at least one voter."""
    return p is not None and int((vis or {}).get("n_voting_identities") or 0) > 0


def detect_video(path: Path, n_frames: int = 12, recovery_enabled: bool = True,
                 alpha: float | None = None) -> dict:
    """Identity-aware video route with an honest no-face fallback.

    route=video_face : visual aggregation + identity drift + audio; verdict
        comes from the promoted video stacker when present, else from the
        documented naive fallback (combined()).
    route=image_court: zero faces in the sampled frames -> whole-frame image
        court on k=4 frames, median, confidence degraded (spec item 5.2).
    recovery_enabled=False is the Phase 3 ladder's own re-entry (V1/V2) —
    one court implementation, no nested recovery (§5.2).
    alpha (hop11/FP-3): explicit per-call operating point — threads through to
        the no-face image court so the D-039 "form α wins on every sub-route"
        law holds by parameter instead of by mutating the USER_ALPHA global.
    """
    if alpha is not None:
        alpha = validate_alpha(alpha, source="alpha")
    sys.path.insert(0, str(WS / "deepfake" / "scripts"))
    from video_score import audio_channel, combined, visual_channel_bundle
    # Load the stacker FIRST: it pins the embedder recorded at train time
    # (D-042), so face embedding/clustering below runs with the same embedder
    # the stacker was trained on — otherwise the first video of a process
    # would be featurized with the default (sface) and scored by an
    # arcface-trained model.
    clf = _load_video_stacker()
    # W4c meta-gate: the SCENE block is computed ONLY when the loaded stacker
    # was trained in the extended space (sentinel = the family's first name).
    # Pre-flip the deployed v2 meta lacks the sentinel -> want_scene False ->
    # zero-cost legacy path. Load-order law preserved: the stacker loads FIRST.
    want_scene = "scene_face_area_mean" in (_VID_STACKER_CACHE["names"] or [])
    # W-AV meta-gate (D-076): the AV channel runs ONLY when the loaded
    # stacker was trained in the 38-feature space (sentinel = avs_present).
    # Pre-flip bundles lack the sentinel -> want_av False -> zero-cost legacy
    # path (no SyncNet, no dense windows, no serve-latency change).
    want_av = "avs_present" in (_VID_STACKER_CACHE["names"] or [])
    vis, tracks, _per_track, _obs = visual_channel_bundle(path, n_frames,
                                                          with_scene=want_scene)
    if vis is None:
        court = _route_image_court(path, alpha=alpha)
        court.update({
            "p_fake_video_combined": court.get("p_fake_fused"),
            "stacker": None, "frame_budget": n_frames,
            "out_of_conflict": False,
            "identities": [], "n_identities": 0, "n_voting_identities": 0,
            "video_score": None, "visual": None,
            "drift": {"evidence": None, "p95": None, "spikes": None,
                      "unavailable_reason": "no_face_route"},
            "audio": {}, "audio_out_of_coverage": False,
            "confidence_degraded": True,
        })
        if recovery_enabled:
            import recovery as recovery_mod
            court["recovery"] = recovery_mod.run("video", court, {
                "path": path, "n_frames": n_frames, "route": "image_court",
                "identity_conflict": False})
        return court

    from video_channels import IdentityDriftProbe, VideoContext, drift_features
    from video_features import AV_FEATURES, compute_row, row_to_X

    cal_p = VIDEO_STACKER.parent / "drift_calibration.json"
    spike = (float(json.loads(cal_p.read_text())["spike_thresh"])
             if cal_p.exists() else None)
    # no track_scores: IdentityDriftProbe.assess never reads ctx.track_scores —
    # scoring every track here (2 CLIP forwards + seeks each) was pure serve
    # latency with zero effect on the verdict.
    ctx = VideoContext(path=path, frames_sampled=n_frames, tracks=tracks)
    out = IdentityDriftProbe(calib_path=cal_p if cal_p.exists() else None).run(ctx)
    feats = drift_features(tracks, spike_thresh=spike)
    drift = {"evidence": None if out.unavailable_reason else out.evidence_score,
             "p95": feats["drift_p95"], "spikes": feats["drift_spikes"],
             "unavailable_reason": out.unavailable_reason,
             "drift_mean": feats["drift_mean"],
             "n_drift_tracks": feats["n_drift_tracks"]}

    aud = audio_channel(path)
    avs, av_diag, av_calib = None, None, None
    if want_av:
        # W-AV serve block (D-076): the coverage calibration rides the bundle
        # (VIDEO_STACKER.parent — the load-time assert guarantees it exists);
        # the AV extractor reuses THIS decode's tracks (D-040 one-featurizer
        # law). Disclosed serve cost: +2-5s/video (dense windows + SyncNet).
        from av_sync import cached_extract
        av_cal_p = VIDEO_STACKER.parent / "av_calibration.json"
        av_calib = json.loads(av_cal_p.read_text()) if av_cal_p.exists() else None
        avres = cached_extract(path, tracks, av_calib, None)
        avs = avres.row()
        av_diag = avres.diagnostics
    if clf is not None:
        row = compute_row(vis, feats, aud, avs)
        p = round(float(clf.predict_proba(row_to_X(row).reshape(1, -1))[0, 1]), 4)
        stacker_tag = VIDEO_STACKER.parent.name
    else:
        p = combined(vis, aud)          # documented naive fallback (pre-promotion)
        stacker_tag = None
    # Strip law (W4c): the scene block is featurizer-internal — the response
    # NEVER carries it, so the top-level schema is byte-stable across the flip.
    vis.pop("scene", None)
    scored = _video_scored(p, vis)
    result = {
        "route": "video_face",
        "p_fake_video_combined": p,
        "p_fake_fused": p,
        "stacker": stacker_tag,
        "frame_budget": n_frames,
        "abstained": not scored,
        # ADVISORY flag only — never overwrites p (mechanism-b, memory/patterns:33)
        "out_of_conflict": bool(vis.get("identity_conflict")),
        # trust/risk are INTENTIONAL CONSTANTS on the video_face route: the
        # video branch has no calibrated confidence model yet, so unlike the
        # image court (whose fusion layer derives trust/risk from evidence) a
        # fixed operating point is the honest ceiling — 0.5/0.4 when scored,
        # 0.3/0.8 on abstention (2026-10-11; documented decision, not drift).
        "trust": 0.5 if scored else 0.3,
        "risk": 0.4 if scored else 0.8,
        "identities": vis["identities"],
        "n_identities": vis["n_identities"],
        "n_voting_identities": vis["n_voting_identities"],
        "video_score": vis.get("video_score"),
        "largest_face_mean": vis.get("largest_face_mean"),
        "drift": drift,
        "audio": {k: v for k, v in (aud or {}).items() if k != "per_segment"},
        "audio_out_of_coverage": bool((aud or {}).get("out_of_coverage", False)),
        "confidence_degraded": False,
        "visual": vis,
    }
    if not scored:
        result["insufficient_evidence"] = [
            {"module": "video_identity_vote", "state": "no_votes",
             "reason": "zero_voting_identities"}]
        result["abstain_reason"] = "zero_voting_identities"
    if want_av:
        # W-AV (D-076): additive response block — the 6 AV features verbatim
        # (the exact values the stacker saw) + coverage transparency. Never
        # overwrites p (mechanism-b law: advisory evidence only).
        result["av"] = {"features": {k: avs[k] for k in AV_FEATURES},
                        "calibrated": av_calib is not None,
                        "reason": (av_diag or {}).get("reason"),
                        "n_sync_windows": (av_diag or {}).get("n_sync_windows")}
    if recovery_enabled:
        import recovery as recovery_mod
        result["recovery"] = recovery_mod.run("video", result, {
            "path": path, "n_frames": n_frames,
            "identity_conflict": bool(vis.get("identity_conflict")),
            "visual": vis, "drift": drift, "audio": aud})
    return result


_AUDIO_MODEL = None
# S1 (D-115): guards the double-checked audio model load.
_AUDIO_MODEL_LOCK = threading.Lock()


class AudioFormatError(RuntimeError):
    """W3 wiring (ruled W2-(ii) accept-list): the court's libsndfile build
    cannot decode every container it is handed (measured W2 2026-10-19:
    ogg-vorbis fail-closed). Fail closed with an honest, actionable error
    instead of a raw traceback."""


def _get_audio_model(device):
    """Process-level cache so batch video scoring loads XLS-R once.

    S1 correctness fix (D-115): the global is now published only after a
    successful load and guarded by a lock. Previously a failed
    ``from_pretrained`` left ``_AUDIO_MODEL`` as None with no lock, so concurrent
    callers could each retry the load (and a partial failure was indistinguishable
    from "not yet loaded").
    """
    global _AUDIO_MODEL
    if _AUDIO_MODEL is None:
        with _AUDIO_MODEL_LOCK:
            if _AUDIO_MODEL is None:
                from transformers import AutoModel, Wav2Vec2FeatureExtractor
                fe = Wav2Vec2FeatureExtractor.from_pretrained(
                    "facebook/wav2vec2-xls-r-300m")
                model = AutoModel.from_pretrained(
                    "facebook/wav2vec2-xls-r-300m").to(device).eval()
                _AUDIO_MODEL = (fe, model)
    return _AUDIO_MODEL


def detect_audio(path: Path, recovery_enabled: bool = True):
    import torch
    import soundfile as sf
    import joblib

    SR = 16000
    SEG = SR * 4
    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as e:
        raise AudioFormatError(
            f"AUDIO FORMAT NOT DECODABLE BY THIS COURT ({type(e).__name__}) — "
            "re-encode to wav, flac, mp3, or ogg (libsndfile cannot open this "
            "container; measured undecodable: aac/m4a)") from e
    wav = wav.mean(axis=1)
    # W3 wiring: TRUE duration from the raw read (frames / original sr). The
    # legacy interp below keeps the frame COUNT unchanged (np.interp output
    # length = len(g) = N), so len(wav)/SR would overcount by sr/SR for any
    # non-16k source (measured hop12: 48k/208s stem reported as 624s) and the
    # min-duration guard would miss short 48k uploads. Scoring path untouched.
    duration_s = wav.shape[0] / sr
    if sr != SR:
        g = np.arange(len(wav)) * (SR / sr)
        wav = np.interp(g, np.arange(len(wav)), wav)
    segs = [wav[i:i + SEG] for i in range(0, max(1, len(wav) - SEG + 1), SEG)][:8] or \
           [np.pad(wav[:SEG], (0, max(0, SEG - len(wav))))]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fe, model = _get_audio_model(device)
    bundle = joblib.load(AUDIO_PROBE)
    ext = path.suffix.lower()
    # W9 (D-079): dormant fused-court branch. Legacy bundles (no "fusion" key)
    # take the EXACT legacy path below — byte-identical behavior. Fused bundles
    # (post-promotion pointer) route to audio_fusion, which fails closed on any
    # missing asset. INERT until STEP 8 promotion moves BOTH pointers on user
    # authorization.
    if isinstance(bundle, dict) and bundle.get("fusion"):
        import audio_fusion
        return audio_fusion.detect_audio_fused(
            path, wav, segs, duration_s, ext, AUDIO_PROBE, recovery_enabled)

    probs = []
    znorms = []
    with torch.no_grad():
        for seg in segs:
            if len(seg) < SEG:
                seg = np.pad(seg, (0, SEG - len(seg)))
            inp = fe(seg, sampling_rate=SR, return_tensors="pt").input_values.to(device)
            h = model(inp).last_hidden_state.mean(dim=1).squeeze(0).float().cpu().numpy()
            x = ((h - bundle["mu"]) / bundle["sd"]).reshape(1, -1)
            probs.append(float(bundle["clf"].predict_proba(x)[0, 1]))
            znorms.append(float(np.linalg.norm(x)))
    del model
    # Coverage gate (D-035): embeddings far outside the training manifold mean
    # the probe is extrapolating — the lab-TTS failure mode measured on
    # Deepfake-Eval-2024 (AUC 0.559, FPR 0.795 with 0% abstention). Off-manifold
    # input => the court abstains instead of voting.
    zmean = float(np.mean(znorms))
    cov_thresh = bundle.get("coverage_threshold")
    ooc = bool(cov_thresh and zmean > cov_thresh)
    result = {
        "p_fake_audio_mean": round(float(np.mean(probs)), 4),
        "segments_analyzed": len(probs),
        "per_segment": [round(p, 4) for p in probs],
        # Phase 3 (§5.2, additive): per-segment z-norms for the A2 coverage vote
        "per_segment_znorm": [round(z, 1) for z in znorms],
        "znorm_mean": round(zmean, 1),
        "coverage_threshold": cov_thresh,
        "out_of_coverage": ooc,
        "abstained": ooc,
        # W3 wiring: duration regime + ruled accept-list flag. Sub-2s uploads
        # sit in the padding regime (W2 padprobe) and never vote.
        "duration_s": round(duration_s, 2),
        "short_upload": bool(duration_s < 2.0),
    }
    if ext == ".mp3":
        result["confidence_degraded"] = True
        result["degraded_reason"] = "mp3 source (accept-list)"
    # Phase 3 recovery ladder — flagged layer only (C-MECHB); recovery_enabled
    # False is the ladder's own A1 re-entry (no nested recovery).
    if recovery_enabled:
        import recovery as recovery_mod
        result["recovery"] = recovery_mod.run(
            "audio",
            {"p_fake_fused": result["p_fake_audio_mean"],
             "abstained": result["abstained"],
             "out_of_coverage": result["out_of_coverage"],
             "short_upload": result["short_upload"],
             "duration_s": result["duration_s"],
             "trust": None, "risk": None},
            {"path": path, "audio_result": result})
    return result


def _alpha_arg(value):
    try:
        return validate_alpha(value, source="--alpha")
    except AlphaError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", default=None, type=_alpha_arg, metavar="A",
                    help="abstention policy: conformal alpha (vendored default 0.10 "
                         "commits at top-prob>=0.90; e.g. 0.3 commits at >=0.70 with "
                         "AUC unchanged on modern exams — see memory D-028)")
    ap.add_argument("file")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    global USER_ALPHA
    USER_ALPHA = args.alpha

    path = Path(args.file)
    assert path.exists(), f"no such file: {path}"
    ext = path.suffix.lower()
    if args.alpha is not None:
        import functools
        import fusion
        fusion.conformal_set = functools.partial(fusion.conformal_set, alpha=args.alpha)
    stacker_clfs = {}
    meta_alpha = None
    if STACKER.exists():
        import joblib
        meta_p = STACKER.with_name("stacker_meta.json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        meta_alpha = meta.get("conformal_alpha")
        try:
            meta_alpha = validate_alpha(
                meta_alpha, source="stacker_meta conformal_alpha")
        except AlphaError as e:
            raise SystemExit(f"[court] {e}") from None
        stacker_clfs[STACKER.parent.name] = {
            "clf": joblib.load(STACKER),
            "module_ids": meta.get("module_ids"),
            "feature_names": meta.get("feature_names"),
            "conflict_p99": meta.get("conflict_p99")}
    if args.alpha is None and meta_alpha is not None:
        # B3: the deployed stacker's operating point binds ONCE for the whole
        # CLI process (no explicit --alpha given; artifacts without the key
        # leave this a no-op)
        import functools
        import fusion
        fusion.conformal_set = functools.partial(fusion.conformal_set, alpha=meta_alpha)
        print(f"[court] conformal alpha={meta_alpha} from stacker_meta", flush=True)

    result = {"file": path.name}
    if ext in IMAGE_EXTS:
        from PIL import Image
        result.update(kind="image", **detect_image(Image.open(path), stacker_clfs,
                                                   original_raw=path.read_bytes()))
    elif ext in VIDEO_EXTS:
        result.update(kind="video", **detect_video(path, args.frames))
    elif ext in AUDIO_EXTS:
        try:
            result.update(kind="audio", **detect_audio(path))
        except AudioFormatError as e:
            print(f"[court] {e}", flush=True)
            return 2
    else:
        print(f"unsupported type: {ext}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"\nARGUS DETECT — {path.name}")
        print("=" * 46)
        kind = result["kind"]
        if kind == "image":
            pf = result["p_fake_fused"]
            verdict = "SYNTHETIC/MANIPULATED" if pf > 0.5 else "AUTHENTIC-LEANING"
            if result["abstained"]:
                verdict += " (court abstains: low confidence)"
            if result.get("out_of_conflict"):
                verdict += " (court abstains: out of conflict — panel unresolved)"
            print(f"fused P(fake): {pf:.3f}  ->  {verdict}")
            print(f"trust {result['trust']:.2f} | risk {result['risk']:.2f}")
            print("evidence (P-fake per module):")
            for k, v in sorted(result["module_evidence"].items(), key=lambda kv: -abs(kv[1] - .5)):
                print(f"  {k:26s} {v:.3f}")
        elif kind == "video":
            print(f"video fused P(fake): {result.get('p_fake_fused')}  "
                  f"-> route {result.get('route')} "
                  f"({'DEGRADED ' if result.get('confidence_degraded') else ''}"
                  f"stacker {result.get('stacker') or 'none'})")
            v = result.get("visual") or {}
            if result.get("route") == "video_face":
                print(f"  video_score {result.get('video_score')} | identities "
                      f"{result.get('n_identities')} (voting "
                      f"{result.get('n_voting_identities')}) | largest_face_mean "
                      f"{result.get('largest_face_mean')} | conflict "
                      f"{result.get('out_of_conflict')}")
                d = result.get("drift") or {}
                print(f"  drift p95 {d.get('p95')} spikes {d.get('spikes')} "
                      f"({d.get('unavailable_reason') or 'ok'})")
            else:
                print(f"  no face in sampled frames -> image court on "
                      f"{result.get('frames_court')} frames "
                      f"(scored {result.get('frames_scored')})")
            a = result.get("audio", {})
            if isinstance(a, dict) and "p_fake_audio_mean" in a:
                print(f"  audio voice-clone P(fake) {a['p_fake_audio_mean']}")
        else:
            pf = result["p_fake_audio_mean"]
            print(f"voice-clone P(fake): {pf:.3f} over {result['segments_analyzed']} segments")
        rec = result.get("recovery")
        if rec:                     # §5.2 recovery line (flagged layer, C-MECHB)
            steps = ",".join(s["step"] for s in (rec.get("attempted_steps") or []))
            rsn = ",".join(rec.get("reasons") or []) or "-"
            print(f"recovery: {rec['outcome']} steps={steps or '-'} reasons={rsn}")
            if rec["outcome"] == "recovered":
                rv = rec.get("verdict") or {}
                if rv.get("p_fake_fused") is not None:
                    print(f"recovered P(fake): {rv['p_fake_fused']:.3f} "
                          f"(penalized trust {rec.get('trust')} / risk {rec.get('risk')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
