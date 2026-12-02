# R2 — V-JEPA2 T2V cross-generator probe (sealed spec v1)

**Date:** 2026-12-02
**Status:** SEALED — measurement only. No wiring, no promotion, no threshold/pointer change, no booking, no commit.
**Named item:** R2 (the only untested, training-legal video-OOD experiment after D-125).
**Approval basis:** user instruction “proceed” on 2026-12-02, interpreted as authorization for this measurement run; D-105 restart conditions (named item + sealed spec + pre-registered bars) are satisfied by this document.

---

## 1. Question

Does a **frozen V-JEPA2 ViT-L/16 linear probe trained only on GenBuster++ T2V** separate **GenVidBench T2V fakes** from **FF++ C23 reals**, with per-generator consistency and an acceptable real-arm false-positive rate?

This is the cross-generator test D-125 did not run. D-125 measured GenBuster 5-fold CV **0.9817** (in-distribution) and FF++ face-swap **0.4935** (chance). It did **not** test GenVidBench, the court’s T2V exam.

## 2. Data (fixed before scoring)

**Train — GenBuster++ T2V only (never GenVidBench):**
- `data/raw/genbuster_plusplus/extracted/video/real` — 1,000 clips
- `data/raw/genbuster_plusplus/extracted/video/fake` — 1,000 clips
- Sample **200 real + 200 fake**, uniform random, seed **20261202**. Random sampling, not `sorted()[:N]` (D-112 found an alphabetical-sampling artifact).

**Exam — GenVidBench Tier-1, evaluation only (never trained on):**
- Exactly the 491 rows in `artifacts/exam_video_t2v_20261011/scores.jsonl`:
  - `kling` 150
  - `opentora` 150
  - `sora` 51
  - `real` 140 (FF++ C23 test split)
- All 491 paths verified on disk on 2026-12-02 (0 missing).
- This is the same manifest as the existing T2V exam, so the result is comparable to the incumbent’s 0.4925 / 0.6297 / 0.5144.

## 3. Features and probe

- Backbone: `facebook/vjepa2-vitl-fpc64-256` (300M), **frozen**, float32, MPS.
- 8 frames, centre 2 s window, resize 256×256, ImageNet-free (same preprocessing as D-125).
- Mean-pooled patch tokens → 1024-d per clip.
- Probe: `StandardScaler` + `LogisticRegression(C=1.0, max_iter=2000)`, fitted on the 400 GenBuster clips only.
- No backbone training, no fine-tuning, no GenVidBench labels in fitting.

## 4. Pre-registered bars

**Primary (must all pass):**

| # | Bar | Threshold |
|---|---|---:|
| P1 | Pooled GenVidBench AUC (351 fakes vs 140 reals) | **≥ 0.75** |
| P2 | Per-generator AUC — kling, opentora, sora | **each ≥ 0.65** |
| P3 | FF++ real-arm FPR at the pre-registered threshold τ | **≤ 10%** |

**τ rule (fixed before scoring):** τ = the **95th percentile of the 5-fold out-of-fold GenBuster real scores** (200 reals; 5% FPR on the training reals). Out-of-fold, not in-sample, so the threshold is not optimistically low. No tuning on GenVidBench.

**Controls (must not indicate a confound):**

| # | Control | Bar |
|---|---|---:|
| C1 | GenBuster reals vs FF++ reals (content/domain control) | AUC **≤ 0.65** |
| C2 | GenBuster fakes vs GenVidBench fakes (generator control) | AUC **≤ 0.65** |

If C1 or C2 exceeds 0.65, the primary AUC is **confounded** and cannot be read as fake detection even if P1–P3 pass.

**Secondary (report-only, no gate):** 5-fold CV AUC on GenBuster; per-generator recall at τ; score distributions; bootstrap 95% CI for pooled AUC (10,000 resamples, seed 20261202).

## 5. Decision rule

- **PASS** = P1 + P2 + P3 + C1 + C2 all clear. Then, and only then, propose a **separate** constrained-fusion spec (FF++/CDF non-regression ≥ −0.02) for approval. No wiring in this run.
- **FAIL** = any primary bar misses, or either control exceeds 0.65. Close R2 at 0; no rescue, no re-threshold, no re-sample under this spec.
- **INCONCLUSIVE** = decode attrition > 5% of either arm. Report and stop; a new spec is required.

## 6. Cost and execution

- ~891 clips × ~1.7 s/clip on MPS ≈ **25–30 min** extraction; LR seconds.
- Output: `artifacts/r2_vjepa_genvid_20261202/{features.npz,scores.jsonl,metrics.json,RESULT.md,SEAL.txt}`.
- Script: `deepfake/scripts/r2_vjepa_genvid.py` (new, ARGUS_ROOT pattern; P0b guard).
- No edits to `integrations/`, no serve-path change, no threshold/pointer change, no booking, no commit.

## 7. What this does not do

- Does not train or fine-tune V-JEPA2.
- Does not use GenVidBench for training.
- Does not wire a new channel into the court.
- Does not change the court score; even a PASS books **0** until a separate fusion spec passes.
- Does not resolve the D-113 router problem; a T2V-specialist channel still needs a label-free way to be selected.

## 8. Seal

This spec is hashed into `artifacts/r2_vjepa_genvid_20261202/SEAL.txt` before any feature extraction. Any change to the bars, data selection, τ rule, or controls requires a new spec version and a new seal.
