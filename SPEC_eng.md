# Spectral Lattice & C2PA AI-Generated Music Detector — Specification

> **Audience:** Non-technical reviewers (Product Managers, Policy & Legal, Trust & Safety, Operations)  
> **Version:** 2026-12-21 Multi-Layer Pipeline (`Stage 0 C2PA` + `lattice.py` Stages 1 & 2, including 30-sample benchmark, non-Suno findings, and robustness sweep)  
> **Korean version:** [SPEC.md](./SPEC.md)

---

## 1. Overview

### 1.1 Purpose
This document explains the **detection principles, 4-stage decision pipeline, tunable parameters, validation results, robustness limits, and operational checklist** for our AI-generated music detector in plain language so non-technical stakeholders can review and approve detection policies.

### 1.2 Key Highlights
- **Explainable, multi-layer evidence (not a black-box score):** Instead of outputting an opaque AI probability, the detector reports **cryptographic provenance declarations (C2PA)** and **exact frequency-domain lattice measurements**.
- **4-Stage Hybrid Architecture:**
  - **Stage 0 (C2PA Content Credentials):** Parses embedded provenance manifests (`Google`, `Suno`, etc.) inside the file header to immediately catch **non-lattice models (e.g., Google Lyria)**.
  - **Stage 1 (Known Catalog Check):** Searches for known generator lattice spacings (e.g., Suno `200 Hz`) across a `±10%` speed/pitch window.
  - **Stage 2 (Unknown Lattice Scan):** Scans `100–6,000 Hz` for statistically significant periodic spikes from previously unseen generators.
- **Instant Policy Simulation:** Adjust decision thresholds and the `Stage 0 C2PA priority` toggle in [dashboard.html](./dashboard.html) to see real-time sensitivity and false-positive impact across the 30-sample benchmark without re-analyzing audio.

### 1.3 Related Files
| File | Description |
|---|---|
| [lattice.py](./lattice.py) | Core acoustic detector (Python CLI). Cleanly separates heavy audio measurement (`measure`) from instant verdict logic (`decide`). |
| [lattice_stats_cache.json](./lattice_stats_cache.json) | Pre-computed acoustic statistics for **30 labeled benchmark samples** (real AI, human, codec-reencoded, synthetic injections, drones). |
| [dashboard.html](./dashboard.html) | Zero-dependency, offline-ready local HTML dashboard (built-in Stage 0 C2PA parser, Web Audio decoding, charts, live slider simulation). |
| [SPEC.md](./SPEC.md) | Korean specification document. |
| [SPEC_eng.md](./SPEC_eng.md) | This document (English specification for non-technical reviewers). |
| [MODEL_MATRIX.md](./MODEL_MATRIX.md) | Multi-layer detection matrix comparing **9 AI music models** (measured vs. literature). |
| [ROBUSTNESS_REPORT.md](./ROBUSTNESS_REPORT.md) | Non-stationary `3–16 kHz` vs. `3–24 kHz` micro-modulation robustness and audio-quality tradeoff report. |
| [README.md](./README.md) | GitHub repository overview and quick-start guide. |

---

## 2. How Detection Works (Plain-Language Guide)

### 2.1 Why AI Audio Leaves a "Comb Pattern" (Spectral Lattice)
Many neural audio decoders convert low-resolution internal representations into 44.1 kHz or 48 kHz audio through **upsampling** (e.g., transposed convolution / zero-insertion).

Like faint grid or checkerboard artifacts left behind when enlarging a digital image, audio upsampling can leave faint, evenly spaced vertical spikes at integer multiples of a base spacing $D$ ($D, 2D, 3D, \dots$ Hz).

- Usually inaudible to human ears, these lines appear **consistently throughout the entire track regardless of melody, lyrics, or instrumentation**.
- For example, Suno samples collected in Nov–Dec 2026 exhibit a consistent **200 Hz lattice**.

### 2.2 Five Safeguards Against False Positives on Real Music & Codecs
1. **High-Frequency Focus (`≥ 3,000 Hz`):** Ignores bass, vocals, and musical harmony fundamentals below 3 kHz, focusing on the upper band where decoder fingerprints stand out more clearly.
2. **Envelope Removal (Residual Extraction):** Subtracts the smooth overall spectral shape so only **razor-thin spikes** remain.
3. **Full-Track Consistency (8 Segments):** One-off cymbal or synth peaks are ignored. The track is split into **8 segments** to verify the lattice persists throughout the song.
4. **Speed & Pitch Shift Tolerance (`±10%`):** Changing playback speed or pitch shifts the entire lattice proportionally. Stage 1 searches `0.90×` to `1.10×` speed to catch modified tracks.
5. **Codec Cutoff Detection & Musical Drone Quarantine:**
   - Lossy codecs (MP3/AAC) cut off high frequencies and leave sparse artifacts above the cutoff. The detector stops scanning where average band energy drops **40 dB below** the `1–4 kHz` reference.
   - Sustained musical tones (**drones**) fill low-frequency lattice points heavily (`300–3,000 Hz`). These are quarantined as **Manual Review (`수동검토`)** rather than auto-flagged.

### 2.3 Stage 0: C2PA Content Credentials Inspection
Modern decoders (such as Google Lyria) suppress upsampling aliasing so well that **no spectral lattice remains**. However, major commercial platforms embed cryptographically structured **C2PA (Content Credentials)** manifests inside exported audio files.

- **How it works:** [dashboard.html](./dashboard.html) runs a zero-dependency **ISO/IEC 19566-5 JUMBF box walker + RFC 8949 CBOR decoder** directly in the browser on MP3, M4A, WAV, and FLAC files prior to audio decoding.
- **What it extracts:** Claim generator & version (`c2pa.claim.v2`), IPTC AI source declarations (`c2pa.actions.v2`, e.g., `trainedAlgorithmicMedia`), watermark notes (e.g., `SynthID`), custom provenance (`com.suno.provenance`), soft bindings (`com.suno.fingerprint.v4`), and X.509 signer / timestamp authority names.
- **Security caveat:** Browser-side parsing inspects manifest *structure and claims* only. Production services must perform **cryptographic signature and certificate-chain validation against a trusted CA list on the server**.

---

## 3. 4-Stage Pipeline & 6 Verdict Grades

### 3.1 Decision Flowchart

```mermaid
flowchart TD
    A["Audio File Input"] --> S0{"Stage 0: C2PA AI Claim Found AND Priority ON?"}
    S0 -- "Yes" --> G_C2PA["C2PA AI Confirmed (acoustic result also recorded)"]
    S0 -- "No (absent / OFF / cache)" --> B["Spectral Analysis & Stage 1: Known Catalog (e.g., Suno 200 Hz, ±10%)"]
    B --> C{"Rule 1: Consistent Segments OR Rule 2: Lower-25% z?"}
    C -- "Yes" --> D{"Low-band (300–3,000 Hz) heavily filled? (Drone?)"}
    D -- "Yes" --> G_MANUAL["Manual Review (possible musical drone)"]
    D -- "No" --> E{"Estimated speed near ±10% search boundary?"}
    E -- "No" --> F{"Median segment z ≥ STRONG_MED?"}
    F -- "Yes" --> G_STRONG["Strong Suspect"]
    F -- "No" --> G_WEAK["Weak Suspect"]
    E -- "Yes (generator ambiguous)" --> H["Stage 2: Unknown Lattice Scan (100–6,000 Hz)"]
    C -- "No" --> H
    H --> I{"Significance Score ≥ SCORE_FLAG? (Bonferroni p < 0.01)"}
    I -- "No" --> G_PASS["Pass (no lattice found / inconclusive)"]
    I -- "Yes" --> J{"Low-band (300–3,000 Hz) heavily filled? (Drone?)"}
    J -- "Yes" --> G_MANUAL
    J -- "No" --> G_UNK["Unknown Lattice (new generator candidate)"]
```

### 3.2 Verdict Grades & Recommended Actions

| Verdict (Dashboard UI Label) | Stage | Meaning | Trigger Condition | Recommended Action |
|---|---:|---|---|---|
| **C2PA AI Confirmed** (`C2PA AI 확인`) | 0 | File carries an explicit C2PA AI-generation declaration | `useC2paStage0` ON + AI IPTC `digitalSourceType` | Confirm via server-side signature verification; log acoustic result alongside |
| **Strong Suspect** (`강한 의심`) | 1 | Known generator lattice is strong and consistent across the song | Stage 1 match + non-edge speed + non-drone + median `seg_z ≥ STRONG_MED` | Prioritize review, enforcement, or request DAW/project provenance |
| **Weak Suspect** (`약한 의심`) | 1 | Known generator lattice persists but is diluted (e.g., mastering/mixing) | Stage 1 match + non-edge speed + non-drone + median `seg_z < STRONG_MED` | Request creator explanation or perform secondary checks |
| **Unknown Lattice** (`미지 격자`) | 2 | Statistically significant periodic spacing **not** in catalog | Stage 1 missed + Stage 2 `score ≥ SCORE_FLAG` + non-drone | Investigate as potential new AI model; profile for catalog addition |
| **Manual Review** (`수동검토`) | Shared | Lattice is strong but fills `300–3,000 Hz` heavily (possible synth/drone) | Stage 1 or 2 hit + `lowband_cov ≥ DRONE_COV` & `pts ≥ DRONE_MIN_PTS` | Do **not** auto-flag; human listening check required |
| **Pass** (`통과`) | 2 | No C2PA AI claim and no statistically significant lattice found | Stage 0 absent/OFF + Stages 1 & 2 below thresholds | Allow through (**Note:** does *not* prove human authorship) |

> **Important:** **`Pass (통과)` does not guarantee human creation.** It only means no C2PA AI claim or spectral lattice fingerprint was detected.

---

## 4. Detailed Decision Rules & Evidence

### 4.0 Stage 0: C2PA AI Declaration Criteria
The parser inspects JUMBF `c2pa` / `c2ma` manifests and checks `digitalSourceType` inside `c2pa.actions` / `c2pa.actions.v2` for:
- `trainedAlgorithmicMedia`, `compositeWithTrainedAlgorithmicMedia`, `algorithmicMedia`, `compositeSynthetic`
- **Additional extracted fields:** `SynthID` / watermark mentions in action descriptions, `c2pa.soft-binding` (e.g., `com.suno.fingerprint.v4`), custom provenance (`com.suno.provenance`), and X.509 issuer / TSA names.
- **Verified examples:**
  - **Google Lyria MP3:** `Google C2PA Core Generator Library`, `trainedAlgorithmicMedia`, `Applied imperceptible SynthID watermark.` → **`C2PA AI Confirmed`** (acoustic verdict: `Pass`)
  - **Suno v6 M4A:** `Suno v6`, `trainedAlgorithmicMedia`, `com.suno.provenance`, `com.suno.fingerprint.v4` → **`C2PA AI Confirmed`** + acoustic **`Strong Suspect`**
- Turning off the **`0단계 C2PA AI 선언 우선 판정`** (`useC2paStage0`) toggle keeps the C2PA card visible while reverting the final badge to the pure acoustic verdict.

### 4.1 Stage 1: Catalog Lattice Check
A **z-score** measures how many standard deviations the true lattice position rises above shifted null positions inside the *same song*. Higher values mean lower chance of coincidence.

The track is split into 8 segments (`NSEG = 8`). Stage 1 triggers if **either** rule passes (**OR**):
- **Rule 1 (Consistent Segments):** Count of segments with `seg_z ≥ SEG_Z (2.0)` is **`≥ SEG_MIN (6)`**  
  *Evidence:* Human tracks max **4/8**; real AI tracks min **7/8**.
- **Rule 2 (Lower 25th Percentile):** 25th percentile `seg_q25` is **`≥ SEG_Q25 (2.0)`**  
  *Why:* Smoothly catches mastered/diluted AI tracks even when 1–2 segments dip slightly.  
  *Evidence:* Human max **1.06**; diluted/mastered AI **2.48 / 2.75**; Suno original/modified min **3.66**.
- **Strong vs. Weak Boundary:** Median `seg_med ≥ STRONG_MED (3.5)` → `Strong Suspect`; otherwise `Weak Suspect`.  
  *Evidence:* Diluted AI **2.95–3.31**; Suno original/modified **≥ 3.81**.
- **Speed-Edge Exclusion (`SPEED_EDGE = 0.005`):** If best speed falls within `0.005` of `0.90` or `1.10`, Stage 1 abstains and hands off to Stage 2 (prevents a `220 Hz` drone from being forced onto `200 Hz × 1.10`).

### 4.2 Stage 2: Unknown Lattice Scan
For tracks not matched in Stage 1, scans spacing `D` from `100` to `6,000 Hz` for persistent narrow lines aligning at `k · D` more often than random chance.
- **Threshold (`SCORE_FLAG = 2.0`):** `−log10(Bonferroni-corrected p-value) ≥ 2.0`, meaning **< 1% probability of chance ($p < 0.01$)** even after accounting for thousands of tested spacings.
- *Evidence:* Human max **0.00**; EnCodec/DAC synthetic injections **10.19–31.18**.

### 4.3 Shared Check: Musical Drone Quarantine
Real sustained synths/drones fill low frequencies (`300–3,000 Hz`) strongly, whereas neural decoder lines are faint and usually buried below 3 kHz.
- If `≥ DRONE_MIN_PTS (8)` lattice points fall inside `300–3,000 Hz` and `≥ DRONE_COV (90%)` contain persistent lines → **`Manual Review`**.
- *Evidence:* Synthetic drones **100%**; Suno originals/variants **21–69%**; diluted AI **7–15%**.

---

## 5. Parameter Review Guide

### 5.1 Stage 0 Policy Switch (`dashboard.html`)
| Switch | Default | When ON | When OFF |
|---|---|---|---|
| `useC2paStage0` | `true` | Prioritizes C2PA AI claims as `C2PA AI Confirmed` (acoustic result shown alongside) | Shows C2PA metadata for reference only; final badge uses pure acoustic verdict |

### 5.2 Real-Time Acoustic Decision Parameters (`DECISION_KEYS`)
All 8 parameters can be adjusted live in [dashboard.html](./dashboard.html) without re-decoding audio.

| Stage | Parameter | Default | Plain Meaning | Raising It | Lowering It | 30-Sample Evidence |
|---|---|---|---|---|---|---|
| 1 | `SEG_Z` | `2.0` | Per-segment z cutoff for "lattice visible" | Stricter (fewer FPR, more misses) | More sensitive (more diluted hits, higher FPR) | Human max 4/8, AI min 7/8 |
| 1 | `SEG_MIN` | `6` | Rule 1: minimum visible segments out of 8 | Only tracks consistent in 7–8/8 | Catches tracks with weaker sections | Human max 4, AI min 7 (`5` still 0 FPR) |
| 1 | `SEG_Q25` | `2.0` | Rule 2: lower-25% segment z threshold (OR with Rule 1) | May miss heavily mastered AI | Catches diluted AI; higher FPR risk | Human max 1.06, diluted AI 2.48/2.75 (`1.5` still 0 FPR) |
| 1 | `STRONG_MED` | `3.5` | Median z boundary between Strong and Weak Suspect | More Weak, fewer Strong (cautious) | More Strong (aggressive) | Diluted AI 2.95–3.31; Suno ≥ 3.81 |
| 1 | `SPEED_EDGE` | `0.005` | Margin near `0.90`/`1.10` excluded from Stage 1 | Sends more edge cases to Stage 2 | Risk of forcing wrong spacing at edge | Safely routes 220 Hz drone (`1.0999`) to Stage 2 |
| 2 | `SCORE_FLAG` | `2.0` | `−log10(Bonferroni p)` threshold (`2.0` = p < 0.01) | Only extreme unknown spacings flagged | More weak candidates for review | Human max 0.00; injections 10.19–31.18 |
| Drone | `DRONE_COV` | `0.9` (`90%`) | Low-band (`300–3,000 Hz`) coverage to trigger drone hold | Fewer tracks quarantined | Risk of quarantining real AI tracks | Synthetic drones 100%; Suno max 69% |
| Drone | `DRONE_MIN_PTS` | `8` | Minimum low-band points required for drone check | Avoids wide-spacing false drone holds | Sparse grids may trigger drone hold | `200–220 Hz`: 12–14 pts; `600–689 Hz`: 4–5 pts |

### 5.3 Recommended Policy Presets
| Preset | Key Changes vs. Default | Best Fit | Tradeoff Summary |
|---|---|---|---|
| **Default (Balanced)** | `SEG_Z=2.0`, `SEG_MIN=6`, `SEG_Q25=2.0`, `STRONG_MED=3.5`, `SCORE_FLAG=2.0` | Standard monitoring & triage | 11/11 AI (100%), 0/9 Human FPR (0%), 2/2 drones quarantined |
| **Sensitive (Diluted AI)** | `SEG_Z=1.8`, `SEG_MIN=5`, `SEG_Q25=1.5`, `SCORE_FLAG=1.5` | Soft workflows (e.g., request creator proof) | Catches weaker mastered AI; narrows margin vs. human max (`trusted`) |
| **Conservative (Low FPR)** | `SEG_Z=2.2`, `SEG_MIN=7`, `SEG_Q25=2.5`, `STRONG_MED=4.0`, `SCORE_FLAG=5.0` | High-stakes actions (takedowns, royalty holds) | Highest confidence only; some diluted AI may downgrade or pass |

### 5.4 Advanced Analysis Parameters (Require Re-Measurement)
| Parameter | Default | Role |
|---|---|---|
| `NFFT` / `HOP` | `16384` / `8192` | Frequency resolution (~2.7–2.9 Hz/bin) and 50% frame overlap |
| `QUIET_PCT` | `30` | Drops quietest 30% of frames (silence/fades) |
| `ENV_BINS` | `41` | Median-filter envelope width (~115 Hz) isolating narrow lines |
| `NSEG` | `8` | Number of segments for track-wide consistency |
| `F_LO` | `3000.0` Hz | Lower frequency cutoff (avoids musical fundamentals) |
| `BW_DROP_DB` | `40.0` dB | Codec low-pass detection drop from `1–4 kHz` reference |
| `CATALOG` | `{"Suno (2026-11~12 samples)": 200.0}` | Known generator spacing dictionary |
| `SPEED_MIN` / `SPEED_MAX` | `0.90` / `1.10` | Speed/pitch search bounds (`±10%`) |
| `LINE_DB` / `MIN_SEG_FRAC` | `2.0` dB / `0.625` | Persistent-line thresholds for Stage 2 (`5/8` segments) |
| `D_MIN` / `D_MAX` | `100.0` / `6000.0` Hz | Stage 2 spacing scan range |
| `TOL_BINS` / `MIN_MATCH` | `1.5` bins / `5` lines | Matching tolerance (~±4 Hz) and minimum matched lines |
| `DRONE_BAND` | `(300.0, 3000.0)` Hz | Low-band drone coverage range |

---

## 6. Validation Summary (Default Settings)

### 6.1 30-Sample Acoustic Benchmark ([lattice_stats_cache.json](./lattice_stats_cache.json))
| Benchmark Group | Count | Result | Key Ranges |
|---|---:|---|---|
| **Real AI — Suno Originals** | 3 | **3 / 3 `Strong Suspect`** | `8/8` segments, `q25` 5.14–7.84, `med` 5.35–8.71 |
| **Real AI — Suno Modified** (pitch/speed/tempo/AAC/MP3) | 6 | **6 / 6 `Strong Suspect`** | `8/8` segments, `q25` 3.66–7.44, `med` 3.81–7.83 |
| **Real AI — Mastered / Diluted** (`꿈꾸던어른`, `KageBow`) | 2 | **2 / 2 `Weak Suspect`** | `7–8/8` segments, `q25` 2.48–2.75, `med` 2.95–3.31 (Stage 2: `0.00`) |
| **Human + Codec Re-encoded** (`Opus`, `MP3`) | 9 | **9 / 9 `Pass` (0% FPR)** | Max `4/8` segments, max `q25` 1.06, max Stage 2 `0.00` |
| **Synthetic Injections** (EnCodec 600 Hz, DAC 689 Hz) | 8 | **6 / 8 Detected** (`Strong` 2, `Weak` 1, `Unknown` 3, `Pass` 2) | `-30 dB`: 4/4; `-40 dB`: 2/4 (`trusted -40 dB` passed) |
| **Synthetic Drones** (220 Hz, -20 dB) | 2 | **2 / 2 `Manual Review`** | Low-band coverage **100%** (12/12 pts) |

### 6.2 Non-Suno AI Model & Stage 0 C2PA Findings
See [MODEL_MATRIX.md](./MODEL_MATRIX.md) for the full 9-model comparison.
- **Google Generative AI / Lyria (44.1 kHz, 192 kbps MP3, 176.5 s):**
  - Pure acoustic result: `z = 1.93`, `1/8` segments, only `1` persistent line above `5 kHz`, Stage 2 `score = 0.00` → **`Pass` (missed acoustically)**. Even `NFFT=65536` and Mid/Side scans found no decoder lattice.
  - With **Stage 0 C2PA**: Detected `Google C2PA Core Generator Library`, `trainedAlgorithmicMedia`, and `Applied imperceptible SynthID watermark.` → **`C2PA AI Confirmed`**.
- **Suno v6 (48 kHz Opus M4A, 259.8 s):**
  - **Stage 0 C2PA:** `Suno v6`, `Suno, Inc.`, `com.suno.provenance`, `com.suno.fingerprint.v4` → **`C2PA AI Confirmed`**.
  - **Acoustic Stages 1–2:** **`Strong Suspect`** (`z = 7.58`, `8/8`, `q25 = 6.41`, `med = 6.94`, `score = 31.62`) — dual-layer verified.

### 6.3 Non-Stationary Micro-Modulation Robustness Summary
See [ROBUSTNESS_REPORT.md](./ROBUSTNESS_REPORT.md) for full sweep tables and audio-quality metrics.

Testing a non-periodic 3-LFO fractional-delay warp (`±0.02%` to `±1.50%`) on the Suno original (`bw = 20,500 Hz`) without global pitch/tempo shifting:

| Experiment | `±0.10%` (`±1.73c`, `LSD≈2.0 dB`) | `±0.20%` (`±3.46c`, `LSD≈3.1 dB`) | `±0.40% – ±1.50%` (`LSD 4.5–7.1 dB`) |
|---|---|---|---|
| **Exp A (`3–16 kHz` only)** — `16–20.5 kHz` untouched | `Strong Suspect` (`z=8.43`, `s2=11.18`) | `Strong Suspect` (`z=4.82`, `6/8`, `s2=8.11`) | **Stage 2 `Unknown Lattice` survives (`score=3.47–3.73`)** (Conservative preset: `Pass`) |
| **Exp B (`3–24 kHz` full high-band)** | `Weak Suspect` (`z=5.52`, `7/8`, `s2=5.17`) | **All presets `Pass`** (`2/8`, `q25=-0.75`, `s2=1.10`) | **All presets `Pass`** (0 persistent lines) |

- **Takeaway:** Warping `3–16 kHz` alone fails to fully evade the default detector because untouched `16–20.5 kHz` lines keep Stage 2 alive. Warping the full `3–24 kHz` band at `±0.20%` bypasses all presets, though at a measurable spectral distortion cost (`LSD = 3.06 dB`).

---

## 7. Known Limitations & Reviewer Checklist

### 7.1 Known Limitations
- **Absence of lattice/C2PA ≠ proof of human authorship:** Aliasing-suppressed models (e.g., Google Lyria) pass acoustic checks, and social-media/platform re-encoding typically strips C2PA metadata.
- **Local vs. server C2PA verification:** [dashboard.html](./dashboard.html) parses manifest structure and claims locally; cryptographic signature & CA trust-list verification must be performed server-side in production.
- **Adversarial micro-modulation:** Full-band time-varying pitch/delay wobble (`≥ ±0.20%`) smears narrow lines beyond the static-speed assumption of `lattice.py`.
- **Harmonic spacing collisions:** Integer multiples of catalog spacings (e.g., `EnCodec 600 Hz = 3 × Suno 200 Hz`) match Stage 1 under the first registered catalog entry.
- **Benchmark size & extreme edits:** Acoustic thresholds are calibrated on 30 tracks; edits exceeding `±10%` speed or extreme low-pass filtering reduce sensitivity.

### 7.2 Reviewer Checklist (using [dashboard.html](./dashboard.html))
1. [ ] Open [dashboard.html](./dashboard.html) and verify default KPIs (`11/11`, `0/9`, `6/8`, `2/2`).
2. [ ] Lower `SEG_Q25` (`1.5 → 1.0`) to observe where human track `trusted` flips to `Weak Suspect` and pick an acceptable policy margin.
3. [ ] Upload representative **human tracks** (including electronic/drone music) and **non-Suno AI tracks**, comparing verdicts with `0단계 C2PA AI 선언 우선 판정` ON and OFF.
4. [ ] Listen to samples in [robustness_samples](./robustness_samples) (especially `B_3-24k_0.20pct.flac`) to evaluate distortion vs. evasion tradeoffs.
5. [ ] Click **CLI 명령어 복사 (Copy CLI Command)** to export agreed acoustic thresholds to [lattice.py](./lattice.py).
