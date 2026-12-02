"""R2 — V-JEPA2 T2V cross-generator probe (sealed spec v1).

Measurement only. Frozen backbone, linear probe, no wiring, no booking, no commit.
Spec: memory/spec_r2_vjepa_genvid_v1.md (hash checked against SEAL.txt).
"""
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

# P0b: repo root via ARGUS_ROOT (default: this file's repo-relative root).
WS = Path(os.environ.get("ARGUS_ROOT") or Path(__file__).resolve().parents[2])
OUT = WS / "artifacts/r2_vjepa_genvid_20261202"
SPEC = WS / "memory/spec_r2_vjepa_genvid_v1.md"
SEAL = OUT / "SEAL.txt"
FEATURES = OUT / "features.jsonl"
SCORES = OUT / "scores.jsonl"
METRICS = OUT / "metrics.json"
RESULT = OUT / "RESULT.md"

FRAMES = 8
SEED = 20261202
N_TRAIN_EACH = 200

GENBUSTER = WS / "data/raw/genbuster_plusplus/extracted/video"
GENVID = WS / "data/raw/genvidbench"
FFPP_REAL = WS / "data/raw/ffpp_mirror/FaceForensics++_C23/real"
T2V_SCORES = WS / "artifacts/exam_video_t2v_20261011/scores.jsonl"

OUT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_seal() -> dict:
    if not SEAL.exists():
        raise SystemExit(f"missing seal: {SEAL}; write it before running")
    seal = json.loads(SEAL.read_text())
    got_spec = sha256(SPEC)
    got_script = sha256(Path(__file__).resolve())
    if got_spec != seal["spec_sha256"]:
        raise SystemExit(f"SPEC CHANGED since seal: {got_spec} != {seal['spec_sha256']}")
    if got_script != seal["script_sha256"]:
        raise SystemExit(f"SCRIPT CHANGED since seal: {got_script} != {seal['script_sha256']}")
    return seal


def build_jobs() -> list[dict]:
    rng = random.Random(SEED)
    reals = sorted(p for p in (GENBUSTER / "real").glob("*.mp4"))
    fakes = sorted(p for p in (GENBUSTER / "fake").glob("*.mp4"))
    if len(reals) < N_TRAIN_EACH or len(fakes) < N_TRAIN_EACH:
        raise SystemExit(f"GenBuster too small: real={len(reals)} fake={len(fakes)}")
    train_reals = rng.sample(reals, N_TRAIN_EACH)
    train_fakes = rng.sample(fakes, N_TRAIN_EACH)

    jobs = []
    for p in train_reals:
        jobs.append({"path": str(p), "label": 0, "generator": "genbuster_real",
                     "split": "train", "file": p.name})
    for p in train_fakes:
        jobs.append({"path": str(p), "label": 1, "generator": "genbuster_fake",
                     "split": "train", "file": p.name})

    rows = [json.loads(line) for line in T2V_SCORES.read_text().splitlines() if line.strip()]
    if len(rows) != 491:
        raise SystemExit(f"T2V exam manifest changed: {len(rows)} rows (expected 491)")
    for r in rows:
        gen = r["generator"]
        if gen == "real":
            p = FFPP_REAL / r["file"]
        else:
            p = GENVID / gen / r["file"]
        if not p.exists():
            raise SystemExit(f"exam file missing: {p}")
        jobs.append({"path": str(p), "label": int(r["label"]), "generator": gen,
                     "split": "exam", "file": r["file"]})
    return jobs


def load_done() -> dict:
    done = {}
    if FEATURES.exists():
        for line in FEATURES.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["path"]] = r
    return done


def main() -> int:
    seal = verify_seal()
    print(f"seal OK: spec={seal['spec_sha256'][:12]} script={seal['script_sha256'][:12]}", flush=True)

    jobs = build_jobs()
    done = load_done()
    todo = [j for j in jobs if j["path"] not in done]
    print(f"jobs={len(jobs)} cached={len(done)} todo={len(todo)}", flush=True)

    if todo:
        import torch
        from transformers import AutoModel
        import torch.nn.functional as F
        from torchcodec.decoders import VideoDecoder
        from torchcodec.samplers import clips_at_regular_timestamps

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"device: {device}; loading V-JEPA2 ...", flush=True)
        t0 = time.time()
        model = AutoModel.from_pretrained(
            "facebook/vjepa2-vitl-fpc64-256", torch_dtype=torch.float32)
        model = model.to(device).eval()
        print(f"loaded in {time.time()-t0:.1f}s", flush=True)

        def decode_clip(path: str, n_frames: int = FRAMES):
            dec = VideoDecoder(path)
            dur = float(getattr(dec.metadata, "duration_seconds", 0.0) or 0.0)
            if dur <= 0:
                dur = 2.0
            center = dur / 2.0
            half = 1.0
            start = max(0.0, center - half)
            end = min(dur, center + half)
            delta = (end - start) / max(n_frames - 1, 1)
            clip = clips_at_regular_timestamps(
                dec, num_frames_per_clip=n_frames, seconds_between_frames=delta,
                seconds_between_clip_starts=1e9, sampling_range_start=start,
                sampling_range_end=end, policy="repeat_last").data[0]
            return clip

        def embed(path: str) -> np.ndarray:
            clip = decode_clip(path)
            x = clip.float() / 255.0
            x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
            x = x.to(device).unsqueeze(0)
            with torch.no_grad():
                out = model.get_vision_features(pixel_values_videos=x)
            v = out if torch.is_tensor(out) else out.last_hidden_state
            return v.mean(dim=1).squeeze(0).float().cpu().numpy()

        failures = []
        t0 = time.time()
        with open(FEATURES, "a") as f:
            for i, j in enumerate(todo):
                try:
                    feat = embed(j["path"])
                    rec = dict(j, feature=feat.tolist())
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    done[j["path"]] = rec
                except Exception as e:
                    failures.append({"path": j["path"], "error": f"{type(e).__name__}: {e}"})
                    print(f"  FAIL {Path(j['path']).name}: {type(e).__name__}: {e}",
                          file=sys.stderr, flush=True)
                if (i + 1) % 20 == 0:
                    el = time.time() - t0
                    print(f"  [{i+1}/{len(todo)}] {el:.0f}s {el/(i+1):.2f}s/clip "
                          f"fail={len(failures)}", flush=True)
        print(f"extraction done in {time.time()-t0:.0f}s; failures={len(failures)}", flush=True)
        if failures:
            (OUT / "failures.json").write_text(json.dumps(failures, indent=2))
    else:
        failures = []

    # Assemble only the sealed jobs (ignore stale cache entries not in this manifest).
    recs = [done[j["path"]] for j in jobs if j["path"] in done]
    missing = [j["path"] for j in jobs if j["path"] not in done]
    X = np.array([r["feature"] for r in recs], dtype=np.float32)
    y = np.array([r["label"] for r in recs], dtype=int)
    split = np.array([r["split"] for r in recs])
    gen = np.array([r["generator"] for r in recs])
    paths = np.array([r["path"] for r in recs])

    train = split == "train"
    exam = split == "exam"
    if train.sum() == 0 or exam.sum() == 0:
        raise SystemExit(f"no features: train={train.sum()} exam={exam.sum()}")

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    Xtr, ytr = X[train], y[train]
    Xex, yex, gex = X[exam], y[exam], gen[exam]

    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xex_s = scaler.transform(Xex)

    clf = LogisticRegression(max_iter=2000, C=1.0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(clf, Xtr_s, ytr, cv=cv, method="predict_proba")[:, 1]
    cv_auc = float(roc_auc_score(ytr, oof))
    tau = float(np.percentile(oof[ytr == 0], 95))

    clf.fit(Xtr_s, ytr)
    exam_scores = clf.predict_proba(Xex_s)[:, 1]

    pooled_auc = float(roc_auc_score(yex, exam_scores))
    real_fpr = float((exam_scores[yex == 0] >= tau).mean())

    per_gen = {}
    for g in ("kling", "opentora", "sora"):
        m = gex == g
        if m.sum() == 0:
            per_gen[g] = {"n": 0, "auc": None, "recall_at_tau": None}
            continue
        yy = np.concatenate([np.zeros((yex == 0).sum(), dtype=int), np.ones(m.sum(), dtype=int)])
        ss = np.concatenate([exam_scores[yex == 0], exam_scores[m]])
        per_gen[g] = {
            "n": int(m.sum()),
            "auc": float(roc_auc_score(yy, ss)),
            "recall_at_tau": float((exam_scores[m] >= tau).mean()),
        }

    # Controls: out-of-fold train scores vs exam scores.
    c1_auc = float(roc_auc_score(
        np.concatenate([np.zeros((ytr == 0).sum()), np.ones((yex == 0).sum())]),
        np.concatenate([oof[ytr == 0], exam_scores[yex == 0]])))
    c2_auc = float(roc_auc_score(
        np.concatenate([np.zeros((ytr == 1).sum()), np.ones((yex == 1).sum())]),
        np.concatenate([oof[ytr == 1], exam_scores[yex == 1]])))

    # Bootstrap CI for pooled AUC.
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(10000):
        idx = rng.integers(0, len(yex), len(yex))
        if len(np.unique(yex[idx])) < 2:
            continue
        boot.append(roc_auc_score(yex[idx], exam_scores[idx]))
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else [None, None]

    attrition = len(missing) / max(1, len(jobs))
    p1 = pooled_auc >= 0.75
    p2 = all(v["auc"] is not None and v["auc"] >= 0.65 for v in per_gen.values())
    p3 = real_fpr <= 0.10
    c1 = c1_auc <= 0.65
    c2 = c2_auc <= 0.65
    if attrition > 0.05:
        decision = "INCONCLUSIVE"
    elif p1 and p2 and p3 and c1 and c2:
        decision = "PASS"
    else:
        decision = "FAIL"

    metrics = {
        "spec": str(SPEC.relative_to(WS)),
        "spec_sha256": seal["spec_sha256"],
        "script_sha256": seal["script_sha256"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "measurement-only; no training of backbone, no wiring, no booking, no commit",
        "model": "facebook/vjepa2-vitl-fpc64-256",
        "frames": FRAMES,
        "seed": SEED,
        "n_train": int(train.sum()),
        "n_train_real": int((ytr == 0).sum()),
        "n_train_fake": int((ytr == 1).sum()),
        "n_exam": int(exam.sum()),
        "n_exam_real": int((yex == 0).sum()),
        "n_exam_fake": int((yex == 1).sum()),
        "n_missing": len(missing),
        "attrition": attrition,
        "cv_auc_genbuster": cv_auc,
        "tau_oof_real_p95": tau,
        "pooled_auc": pooled_auc,
        "pooled_auc_ci95": ci,
        "real_arm_fpr_at_tau": real_fpr,
        "per_generator": per_gen,
        "controls": {"c1_content_train_real_vs_exam_real": c1_auc,
                     "c2_generator_train_fake_vs_exam_fake": c2_auc},
        "bars": {
            "p1_pooled_auc_ge_0.75": bool(p1),
            "p2_each_generator_ge_0.65": bool(p2),
            "p3_real_fpr_le_0.10": bool(p3),
            "c1_content_le_0.65": bool(c1),
            "c2_generator_le_0.65": bool(c2),
        },
        "decision": decision,
    }
    METRICS.write_text(json.dumps(metrics, indent=2))

    with open(SCORES, "w") as f:
        for p, yy, gg, ss, sp in zip(paths, y, gen, clf.predict_proba(
                scaler.transform(X))[:, 1], split):
            f.write(json.dumps({"path": p, "label": int(yy), "generator": str(gg),
                                "split": str(sp), "p_fake": float(ss)}) + "\n")

    lines = [
        "# R2 — V-JEPA2 T2V cross-generator probe",
        "",
        f"**Decision: {decision}**",
        "",
        "| Bar | Result | Pass |",
        "|---|---:|---|",
        f"| P1 pooled AUC ≥ 0.75 | **{pooled_auc:.4f}** (95% CI {ci[0]:.3f}–{ci[1]:.3f}) | {p1} |",
        f"| P2 each generator ≥ 0.65 | kling {per_gen['kling']['auc']:.3f} · opentora {per_gen['opentora']['auc']:.3f} · sora {per_gen['sora']['auc']:.3f} | {p2} |",
        f"| P3 real-arm FPR ≤ 10% | **{real_fpr*100:.2f}%** at τ={tau:.4f} | {p3} |",
        f"| C1 content control ≤ 0.65 | **{c1_auc:.3f}** | {c1} |",
        f"| C2 generator control ≤ 0.65 | **{c2_auc:.3f}** | {c2} |",
        "",
        f"GenBuster 5-fold CV AUC: **{cv_auc:.4f}** (in-distribution sanity, not a bar).",
        f"Attrition: {len(missing)}/{len(jobs)} ({attrition*100:.2f}%).",
        "",
        "## Reading",
        "",
    ]
    if decision == "PASS":
        lines += [
            "The frozen T2V probe transfers to GenVidBench and clears the real-arm FPR bar.",
            "This is **not** a score booking and **not** a wiring approval. The next step is a",
            "separate constrained-fusion spec with FF++/CDF non-regression ≥ −0.02, plus the",
            "D-113 router problem as its first bar.",
        ]
    elif decision == "FAIL":
        lines += [
            "The probe does not clear the pre-registered bars. R2 closes at 0 under this spec.",
            "No re-threshold, no re-sample, no rescue.",
        ]
    else:
        lines += [
            "Decode attrition exceeded 5%; the result is not readable. A new spec is required.",
        ]
    lines += [
        "",
        "## Caveats",
        "",
        "- The exam's real arm is FF++ face video; the fake arm is full-frame T2V. The C1 control",
        "  measures whether the probe is separating content domains rather than fakeness.",
        "- The exam is the same 491-clip manifest as the incumbent T2V exam, so per-generator",
        "  numbers are comparable but inherit its selection bias.",
        "- Single seed, single probe form (mean-pool + LR). No layer-wise probing, no ViT-G.",
        "",
        f"Receipts: `{OUT.relative_to(WS)}/{{features.jsonl,scores.jsonl,metrics.json,SEAL.txt}}`.",
        "",
        "No training of the backbone, no wiring, no threshold/pointer change, no booking, no commit.",
    ]
    RESULT.write_text("\n".join(lines) + "\n")

    print(json.dumps(metrics, indent=2))
    print(f"\nwrote {RESULT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
