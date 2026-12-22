# Spectral Lattice & C2PA AI-Generated Music Detector — Specification

> **Audience:** Non-technical reviewers (Product Managers, Policy & Legal, Trust & Safety, Operations)  
> **Version:** 2026-12-22 Multi-Layer Pipeline (`Stage 0 C2PA` + `Parallel 1A‖1B` + `Stage 2` + `Stage 1D Codec Frame Rate`)  
> **Korean version:** [SPEC.md](./SPEC.md)

---

## 1. Overview

### 1.1 Purpose
This document explains the **detection principles, multi-layer decision pipeline, tunable parameters, 30-sample validation results, robustness limits, and operational checklist** for our AI-generated music detector in plain language so non-technical stakeholders can review and approve detection policies.

### 1.2 Key Highlights
- **Explainable, multi-layer evidence:** Instead of relying on an opaque score alone, the detector presents **cryptographic provenance declarations (C2PA)**, **exact spectral lattice measurements**, and **per-frequency decoder artifact evidence**.
- **Stage 0 C2PA + Parallel `1A ‖ 1B` Acoustic Check + Stage 2 Scan:**
  - **Stage 0 (C2PA Content Credentials):** Parses embedded provenance manifests (`Google`, `Suno`, `Producer.ai`, etc.) prior to decoding to immediately catch **non-lattice models (e.g., Google Lyria, Producer.ai)**.
  - **Stage 1A (Known Catalog Lattice):** Searches for known generator lattice spacings (e.g., Suno `200 Hz`) across a `±10%` speed/pitch window.
  - **Stage 1B (iSTFT / Upsampling Artifacts — parallel OR with 1A):** Detects sparse, fixed-frequency decoder spikes across 15 canonical candidates (`3–18 kHz`, Liu & Liu, arXiv:2609.32050 §3.1.2). If **either `1A` or `1B`** triggers, Stage 1 flags the track.
  - **Stage 2 (Unknown Lattice Scan):** Scans `100–6,000 Hz` for statistically significant periodic spikes from previously unseen generators.
  - **Stage 1D (Codec Frame Rate, exploratory):** If nothing above fires, checks high-band loudness for a `25 Hz` codec periodicity. It exists to catch lattice-free Lyria output acoustically and is capped at `Weak Suspect`.
- **Instant Policy Simulation:** Adjust all **17 acoustic decision parameters** (`DECISION_KEYS`) and the `Stage 0 C2PA priority` toggle in [dashboard.html](./dashboard.html) to see real-time sensitivity and false-positive impact across the 30-sample benchmark.

### 1.3 Related Files
| File | Description |
|---|---|
| [lattice.py](./lattice.py) | Core acoustic detector (Python CLI): `1A` catalog lattice + `1B` iSTFT/decoder artifacts (parallel OR) + `2` unknown lattice scan + `1D` frame rate + Stage 0 C2PA (`measure` / `decide` split). |
| [lattice_stats_cache.json](./lattice_stats_cache.json) | Pre-computed acoustic statistics for **30 labeled benchmark samples** (real AI, human, codec-reencoded, synthetic injections, drones). |
| [dashboard.html](./dashboard.html) | Zero-dependency, offline-ready local HTML dashboard (Stage 0 C2PA, `1A‖1B`, Stage 2, Stage 1D, charts, live sliders). |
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

### 2.4 Stage 1B: Decoder-Guided iSTFT / Upsampling Artifacts
Some neural vocoders/decoders (`iSTFTNet`, `CosyVoice2`, `OpenVoice`, `HiFi-GAN`, etc.) leave a **few isolated fixed-frequency spikes** at frame-rate ($F_s/H$) or transposed-conv multiples rather than a dense `200 Hz` comb.

- **Method (Liu & Liu, arXiv:2609.32050 §3.1.2):** Evaluates **15 canonical candidate frequencies (`3–18 kHz`)**, subtracting the average prominence of neighboring reference peaks from each candidate's local peak prominence ($P$) to obtain **excess prominence ($\Delta P$, dB)** across 8 segments.
- **LFCC Diagnostic Summary (§3.2):** Computes static/$\Delta$/$\Delta\Delta$ interquartile ranges (`P90−P10`) and 8 log-spaced `1–50 Hz` temporal modulation bands from 40 LFCC coefficients (`20 ms` Hann / `10 ms` hop, 70 linear filters `0–8 kHz`).

---

## 3. Multi-Layer Pipeline & 6 Verdict Grades

### 3.1 Decision Flowchart

```mermaid
flowchart TD
    A["Audio File Input"] --> S0{"Stage 0: C2PA AI Claim Found AND Priority ON?"}
    S0 -- "Yes" --> G_C2PA["C2PA AI Confirmed (acoustic result also recorded)"]
    S0 -- "No (absent / OFF / cache)" --> B1["Stage 1A: Known Catalog Lattice (e.g., Suno 200 Hz, ±10%)"]
    S0 -- "No (absent / OFF / cache)" --> B2["Stage 1B: iSTFT/Upsampling Artifacts (15 candidates, arXiv:2609.32050)"]
    B1 --> OR{"1A OR 1B Triggered?"}
    B2 --> OR
    OR -- "Yes (1A · 1B · 1A+1B)" --> D{"1A Low-band Drone? (300–3,000 Hz)"}
    D -- "Yes" --> G_MANUAL["Manual Review (possible musical drone)"]
    D -- "No" --> E{"Speed near ±10% edge? (1A only)"}
    E -- "No" --> G_SUS["Strong / Weak Suspect (substage: 1A · 1B · 1A+1B)"]
    E -- "Yes (generator ambiguous)" --> H["Stage 2: Unknown Lattice Scan (100–6,000 Hz)"]
    OR -- "No" --> H
    H --> I{"Significance Score ≥ SCORE_FLAG? (Bonferroni p < 0.01)"}
    I -- "No" --> S1D{"Stage 1D: 25 Hz codec periodicity?"}
    S1D -- "Yes" --> G_1D["Weak Suspect (1D)"]
    S1D -- "No" --> G_PASS["Pass (no lattice/spike found / inconclusive)"]
    I -- "Yes" --> J{"Low-band (300–3,000 Hz) heavily filled? (Drone?)"}
    J -- "Yes" --> G_MANUAL
    J -- "No" --> G_UNK["Unknown Lattice (new generator candidate)"]
```

### 3.2 Verdict Grades & Recommended Actions

| Verdict (Dashboard UI Label) | Stage | Meaning | Trigger Condition | Recommended Action |
|---|---:|---|---|---|
| **C2PA AI Confirmed** (`C2PA AI 확인`) | 0 | File carries an explicit C2PA AI-generation declaration | `useC2paStage0` ON + AI IPTC `digitalSourceType` | Confirm via server-side signature verification; log acoustic result alongside |
| **Strong Suspect** (`강한 의심`) | 1 (`1A`·`1B`·`1A+1B`) | Strong, consistent catalog lattice (`1A`) or iSTFT/decoder artifacts (`1B`) | `1A` (`seg_med ≥ STRONG_MED`, non-edge, non-drone) OR `1B` (≥ 3 matches, or 2 matches with a strong peak) | Prioritize review, enforcement, or request DAW/project provenance |
| **Weak Suspect** (`약한 의심`) | 1 (`1A`·`1B`·`1A+1B`·`1D`) | Consistent but weaker/diluted `1A` lattice or 2-peak `1B` match | `1A` (`seg_med < STRONG_MED`, non-edge, non-drone) OR `1B` (2 matches, no strong peak) OR `1D` (nothing else detected) | Request creator explanation or perform secondary checks |
| **Unknown Lattice** (`미지 격자`) | 2 | Statistically significant periodic spacing **not** in catalog | `1A` & `1B` missed + Stage 2 `score ≥ SCORE_FLAG` + non-drone | Investigate as potential new AI model; profile for catalog addition |
| **Manual Review** (`수동검토`) | Shared | Lattice is strong but fills `300–3,000 Hz` heavily (possible synth/drone) | `1A` or `2` hit + `lowband_cov ≥ DRONE_COV` & `pts ≥ DRONE_MIN_PTS` | Do **not** auto-flag; human listening check required |
| **Pass** (`통과`) | 2 | No C2PA AI claim and no statistically significant lattice or decoder spike | Stage 0 absent/OFF + `1A`, `1B`, `2` below thresholds | Allow through (**Note:** does *not* prove human authorship) |

> **Important:** **`Pass (통과)` does not guarantee human creation.**

---

## 4. Detailed Decision Rules & Evidence

### 4.0 Stage 0: C2PA AI Declaration Criteria
`lattice.py` applies the same rule as the dashboard; `--set USE_STAGE0=false` prints the acoustic verdict only. Neither implementation **verifies the signature**.

The parser inspects JUMBF `c2pa` / `c2ma` manifests and checks `digitalSourceType` inside `c2pa.actions` / `c2pa.actions.v2` for:
- `trainedAlgorithmicMedia`, `compositeWithTrainedAlgorithmicMedia`, `algorithmicMedia`, `compositeSynthetic`
- **Additional extracted fields:** `SynthID` / watermark mentions in action descriptions, `c2pa.soft-binding` (e.g., `com.suno.fingerprint.v4`), custom provenance (`com.suno.provenance`), and X.509 issuer / TSA names.
- **Verified examples:**
  - **Google Lyria MP3:** `Google C2PA Core Generator Library`, `trainedAlgorithmicMedia`, `Applied imperceptible SynthID watermark.` → **`C2PA AI Confirmed`** (acoustic verdict: `Weak Suspect (1D)`)
  - **Suno v6 M4A:** `Suno v6`, `trainedAlgorithmicMedia`, `com.suno.provenance`, `com.suno.fingerprint.v4` → **`C2PA AI Confirmed`** + acoustic **`Strong Suspect (1A+1B)`**
  - **Producer.ai MP3 (×3, generated with Lyria):** `producer_ai 1.0.0`, `trainedAlgorithmicMedia` → **`C2PA AI Confirmed`** (acoustic verdict: 2 × `Weak Suspect (1D)`, `ai_3` `Pass`)
- Turning off the **`0단계 C2PA AI 선언 우선 판정`** (`useC2paStage0`) toggle keeps the C2PA card visible while reverting the final badge to the pure acoustic verdict (`1A‖1B` / `2`).

### 4.1 Stage 1A: Catalog Lattice Check
A **z-score** measures how many standard deviations the true lattice position rises above shifted null positions inside the *same song*. Higher values mean lower chance of coincidence.

The track is split into 8 segments (`NSEG = 8`). Stage 1 triggers if **either** rule passes (**OR**):
- **Rule 1 (Consistent Segments):** Count of segments with `seg_z ≥ SEG_Z (2.0)` is **`≥ SEG_MIN (6)`**  
  *Evidence:* Human tracks max **4/8**; real AI tracks min **7/8**.
- **Rule 2 (Lower 25th Percentile):** 25th percentile `seg_q25` is **`≥ SEG_Q25 (2.0)`**  
  *Why:* Smoothly catches mastered/diluted AI tracks even when 1–2 segments dip slightly.  
  *Evidence:* Human max **1.06**; diluted/mastered AI **2.48 / 2.75**; Suno original/modified min **3.66**.
- **Strong vs. Weak Boundary:** Median `seg_med ≥ STRONG_MED (3.5)` → `Strong Suspect`; otherwise `Weak Suspect`.  
  *Evidence:* Diluted AI **2.95–3.31**; Suno original/modified **≥ 3.81**.
- **Speed-Edge Exclusion (`SPEED_EDGE = 0.005`):** If best speed falls within `0.005` of `0.90` or `1.10`, Stage 1A abstains and hands off to Stage 2 (prevents a `220 Hz` drone from being forced onto `200 Hz × 1.10`).

### 4.1.2 Stage 1B: iSTFT / Upsampling Decoder Artifacts (Parallel OR with 1A)
When `USE_STAGE1B = true` (default), runs in parallel with Stage 1A across **15 canonical candidate frequencies** within the valid bandwidth (`bw`): `3000, 4000, 5512.5, 6000, 8000, 8268.75, 9000, 10000, 11025, 12000, 13781.25, 14000, 16000, 16537.5, 18000 Hz`.
- **Per-candidate hit:** 8-segment median excess prominence `seg_med ≥ ART_EXCESS_DB (3.0 dB)` **AND** segment hits with `ΔP ≥ ART_SEG_DB (2.0 dB)` `≥ ART_SEG_MIN (6/8)`.
- **Track trigger (OR):**
  - **Rule 1 (Multi-peak):** Matched candidates `≥ ART_MIN_PEAKS (2)`.
  - **Rule 2 (Single strong peak, `ART_SINGLE_RULE`, off by default):** Any candidate with `seg_med ≥ ART_SINGLE_STRONG_DB (5.5 dB)` **AND** `≥ ART_SEG_MIN (6/8)` segment hits. When off, a lone peak is only noted in the `Pass` reason.
- **Severity:** A Rule 1 match with a strong peak (`≥ 5.5 dB`) or `≥ 3` matches → **`Strong Suspect`**; otherwise (2 matches) → **`Weak Suspect`** (`substage`: `1B`, or `1A+1B` when both fire).
- **Empirical note:** `Suno v6` fires `1A+1B` (`8 kHz +7.57 dB / 8/8`, `4 kHz +4.89 dB / 8/8`). `Google Lyria`, `Producer.ai`, and `DiffRhythm` show `0/8` hits across all candidates. One 2012 acoustic human track (`St_Acou_1`) triggered `1B` at `3000 Hz (+7.32 dB / 8/8)` due to sustained harmonic resonance (quarantined to `Manual Review` by Stage 1A drone check).

### 4.1.3 Stage 1D: Codec Frame-Rate Periodicity (Exploratory, capped at `Weak Suspect`)
Looks for the **time-domain periodicity** a neural codec's token/frame rate leaves in high-band loudness. It only raises a track to `Weak Suspect` (`substage: 1D`) when `1A`, `1B`, and Stage 2 all find nothing; it never changes another verdict.

- **Measure:** In up to 200 s from the middle of the track, how many times above the local background the `25 Hz` and `50 Hz` components are, in the log-loudness changes of six bands (`2–15 kHz`). Large changes are clipped at `FR_CLIP (2×)` the median so drum hits do not mask a weak codec period.
- **Rule:** **Only the `25 Hz` component** decides: `≥ FR_MIN (8.0×)` and not caused by the beat.
  - *Why not 50 Hz:* the Opus codec works in 20 ms (50 Hz) frames. After encoding 8 human tracks to Opus 128k, 7 showed a 50 Hz component of 16–217×. 25 Hz was unaffected.
- **Beat exclusion:** Any of these counts as beat:
  - *Neighbouring line:* the strongest line within `±0.06 Hz` is not exactly at 25 Hz (e.g. the Avicii beat line at 24.974 Hz).
  - *Narrow even spacing (0.4–6 Hz):* at least 3 of the 4 neighbours have similar strength (40% or more).
  - *Wide even spacing (6–12.6 Hz, 8th/16th notes):* 25 Hz is a whole multiple of the spacing and at least 3 of the 4 neighbours have 10% or more.
- **Measured (2026-12-22, original files, CLI engine):**

| Audio | Measured tempo | 25 Hz (decides) | 50 Hz (reference) | Result |
|---|---:|---:|---:|---|
| Lyria `When_the_Mountain_Sleeps` (Google C2PA) | 120 | 55.5 | 47.4 | Detected |
| Lyria `Firelit_Ancestors` (Google C2PA) | 120 | 15.7 | 35.9 | Detected |
| Lyria `Rite_of_the_Iron_Throat` (Google C2PA) | 124 | 28.8 | 32.4 | Detected |
| Lyria `ai_1` (Producer.ai) | - | 21.5 | 24.2 | Detected |
| Lyria `ai_2` (Producer.ai) | - | 19.2 | 8.8 | Detected |
| Lyria `ai_3` (Producer.ai) | 122 | 3.9 | 11.9 | **Missed** |
| Human: Avicii `Hey Brother` | ~124.9 | 5.5 | 1.4 | Pass |
| Human: 16 others | - | max 2.5 | max 3.1 | 0 false positives |

  The five detected tracks are also detected after AAC-128k re-encoding and with browser decoding. The C2PA claim in `ai_1–3` only says `producer_ai 1.0.0`; the Lyria label comes from the person who supplied the files.

- **125 BPM modification test (2026-12-22):** Generated tracks at exactly 125 BPM are hard to obtain, so existing samples were modified.

| Method | Lyria (4 tracks) | Human (Avicii, Daft Punk, `trusted`, Jeff Mills) |
|---|---|---|
| A. Speed change (the codec period also moves off 25 Hz) | 1D detected 0/4 | 1D false positives 0/4 |
| B. 40 ms cuts, tempo only (codec period stays at 25 Hz) | 1D detected 0/4 | 1D false positives 0/3 |
| C. 20 ms cuts, tempo only | 1D detected 0/4 | 1D false positives 0/3 |

  **Stage 1D does not catch Lyria at 125 BPM.** The 12th beat harmonic falls exactly on 25 Hz and cannot be told apart from the codec. The previous rule flagged the human track `trusted` in this test; the wide-spacing check fixes that. Jeff Mills is originally 137.5 BPM, so only A was tested.

- **By length:** 5/6 detected at 120 s, 5/6 at 90 s, 4/6 at 60 s, 1/6 at 30 s, with 0 of 17 human items flagged at any of these lengths.
- **Limits:**
  - **Small sample:** 6 Lyria tracks and 17 human items, and the threshold and rules were set while looking at this data, so these are not independent performance figures. Eight of the 17 human items are excerpts from one classical album; two K-pop tracks and the Avicii file are assumed human.
  - **Tempo overlap:** Lyria tracks at tempos with a beat harmonic on 25 Hz (such as 100, 125, and 150 BPM) are missed. Around 125 BPM the affected range is about `±0.3 BPM`.
  - **Speed changes:** Not handled; the period moves away from 25 Hz.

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

### 5.2 Real-Time Acoustic Decision Parameters (17 `DECISION_KEYS`)
All 14 parameters can be adjusted live in [dashboard.html](./dashboard.html) without re-decoding audio.

| Stage | Parameter | Default | Plain Meaning | Raising It | Lowering It | Evidence |
|---|---|---|---|---|---|---|
| 1A | `SEG_Z` | `2.0` | Per-segment z cutoff for "lattice visible" | Stricter (fewer FPR, more misses) | More sensitive (more diluted hits, higher FPR) | Human max 4/8, AI min 7/8 |
| 1A | `SEG_MIN` | `6` | Rule 1: minimum visible segments out of 8 | Only tracks consistent in 7–8/8 | Catches tracks with weaker sections | Human max 4, AI min 7 (`5` still 0 FPR) |
| 1A | `SEG_Q25` | `2.0` | Rule 2: lower-25% segment z threshold (OR with Rule 1) | May miss heavily mastered AI | Catches diluted AI; higher FPR risk | Human max 1.06, diluted AI 2.48/2.75 (`1.5` still 0 FPR) |
| 1A | `STRONG_MED` | `3.5` | Median z boundary between Strong and Weak Suspect | More Weak, fewer Strong (cautious) | More Strong (aggressive) | Diluted AI 2.95–3.31; Suno ≥ 3.81 |
| 1A | `SPEED_EDGE` | `0.005` | Margin near `0.90`/`1.10` excluded from Stage 1A | Sends more edge cases to Stage 2 | Risk of forcing wrong spacing at edge | Safely routes 220 Hz drone (`1.0999`) to Stage 2 |
| 1B | `USE_STAGE1B` | `true` | Enables parallel Stage 1B OR detection | — | Reverts to Stage `1A` + `2` only | Backward-compatibility & ablation toggle |
| 1B | `ART_EXCESS_DB` | `3.0` dB | Min 8-segment median excess prominence (`ΔP`) | Fewer resonant false positives | More sensitive to faint decoder spikes | Suno v6 `8 kHz +7.57 dB`; Lyria max `+1.94 dB` |
| 1B | `ART_SEG_DB` | `2.0` dB | Per-segment `ΔP` threshold for consistency count | Requires stronger persistence | Counts intermittent spikes | Mirrors `SEG_Z` across 8 segments |
| 1B | `ART_SEG_MIN` | `6` | Minimum consistent segments out of 8 per candidate | Requires 7–8/8 persistence | Allows partial dropout | Matches `SEG_MIN = 6` |
| 1B | `ART_MIN_PEAKS` | `2` | Rule 1: min matched candidate frequencies | Demands multi-frequency alignment | Single peak can flag `Weak Suspect` | Suno v6 matches 4 candidates (4k/8k/14k/18k) |
| 1B | `ART_SINGLE_RULE` | `false` | Rule 2: grade `Strong Suspect` on one strong peak alone | — | Lone peak is only noted | On: 4 of 17 human items flagged; off: 0 |
| 1B | `ART_SINGLE_STRONG_DB` | `5.5` dB | Upgrades a Rule 1 match to `Strong Suspect` (also the Rule 2 cutoff when enabled) | Fewer upgrades | More upgrades | Suno v6 `8 kHz +7.57 dB` |
| 1D | `USE_STAGE1D` | `true` | Checks codec frame-rate periodicity when all other stages find nothing | — | Previous behaviour without 1D | See §4.1.3 |
| 1D | `FR_MIN` | `8.0`× | Min ratio of the 25 Hz component to local background | Stricter, fewer false positives | Catches shorter clips, more false positives | Lyria 5 of 6 at 15.7–55.5; human max 5.5 |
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
| `FR_FREQS` / `FR_MAX_SEC` | `25, 50` Hz / `200` s | Rates measured by Stage 1D (only 25 Hz decides; 50 Hz is reference) and the length measured (middle of the track) |
| `FR_CLIP` | `2.0`× | Stage 1D cap on large loudness changes such as drum hits, relative to the median |
| `ARTIFACT_CANDIDATES` | `3000–18000 Hz` (15 freqs) | Canonical iSTFT / upsampling candidate frequencies for Stage 1B |
| `ART_BG_LO` / `ART_BG_HI` | `4.0` / `40.0` Hz | Background offset window for Stage 1B local prominence ($P$) |
| `ART_REF_LO` / `ART_REF_HI` / `ART_REF_PER_SIDE` | `8.0` / `40.0` Hz / `6` | Neighboring reference-peak range and count per side for excess prominence ($\Delta P$) |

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
- **Google Lyria MP3 (×3: `When_the_Mountain_Sleeps`, `Firelit_Ancestors`, `Rite_of_the_Iron_Throat`, 44.1 kHz, 192 kbps):**
  - **Stage 0 C2PA:** All 3 detected (`Google C2PA Core Generator Library`, `trainedAlgorithmicMedia`, `Applied imperceptible SynthID watermark.`) → **`C2PA AI Confirmed`**.
  - **Acoustic:** `1A`, `1B`, and Stage 2 miss all 3; `1D` detects all 3 → **`Weak Suspect (1D)`**.
- **Lyria MP3 generated via Producer.ai (×3: `ai_1–3`, 48 kHz, 128 kbps):**
  - **Stage 0 C2PA:** All 3 detected (`producer_ai 1.0.0`, `trainedAlgorithmicMedia`) → **`C2PA AI Confirmed`**.
  - **Acoustic:** `1A`, `1B` (max `+0.50 dB / 0 hits`), and Stage 2 miss all 3. `1D` detects `ai_1` and `ai_2` → **`Weak Suspect (1D)`**; `ai_3` is **`Pass` (missed)**.
- **Human electronic track, Avicii `Hey Brother` (44.1 kHz, 192 kbps MP3, 258.8 s):** No C2PA, nothing detected at any stage → **`Pass`**.
- **Suno v6 (48 kHz Opus M4A, 259.8 s):**
  - **Stage 0 C2PA:** `Suno v6`, `Suno, Inc.`, `com.suno.provenance`, `com.suno.fingerprint.v4` → **`C2PA AI Confirmed`**.
  - **Acoustic (`1A‖1B` & `2`):** **`Strong Suspect (1A+1B)`** (`1A z = 7.56, 8/8`, `1B 8 kHz +7.57 dB / 8/8`, `Stage 2 34.14`) — dual-layer verified.

### 6.3 Non-Stationary Micro-Modulation Robustness Summary
See [ROBUSTNESS_REPORT.md](./ROBUSTNESS_REPORT.md) for full sweep tables and audio-quality metrics.

Testing a non-periodic 3-LFO fractional-delay warp (`±0.02%` to `±1.50%`) on the Suno original (`bw = 20,500 Hz`) without global pitch/tempo shifting:

| Experiment | `±0.10%` (`±1.73c`, `LSD≈2.0 dB`) | `±0.20%` (`±3.46c`, `LSD≈3.1 dB`) | `±0.40% – ±1.50%` (`LSD 4.5–7.1 dB`) |
|---|---|---|---|
| **Exp A (`3–16 kHz` only)** — `16–20.5 kHz` untouched | `Strong Suspect` (`z=8.43`, `s2=11.18`) | `Strong Suspect` (`z=4.82`, `6/8`, `s2=8.11`) | **Stage 2 `Unknown Lattice` survives (`score=3.47–3.73`)** (Conservative preset: `Pass`) |
| **Exp B (`3–24 kHz` full high-band)** | `Weak Suspect` (`z=5.52`, `7/8`, `s2=5.17`) | **All presets `Pass`** (`2/8`, `q25=-0.75`, `s2=1.10`) | **All presets `Pass`** (0 persistent lines) |

- **Takeaway:** Warping `3–16 kHz` alone fails to fully evade the default detector because untouched `16–20.5 kHz` lines keep Stage 2 alive. Warping the full `3–24 kHz` band at `±0.20%` bypasses all presets, though at a measurable spectral distortion cost (`LSD = 3.06 dB`).

### 6.4 Stage 1C Advisory Gauge Removed (2026-12-22)
The 31-track Stage 1C score was advisory only and did not separate human from AI music reliably, so it was removed from the dashboard.
- **Three tracks outside the training set:** the human Avicii track scored `66.2%`, above Lyria `Firelit_Ancestors` (`40.5%`) and `Rite_of_the_Iron_Throat` (`44.1%`).
- **31-track cross-validation:** `AUC 0.852` (native), `0.867` (AAC-128k). The held-out-family figures are not valid because the 3 `Producer.ai` tracks turned out to be Lyria output.

---

## 7. Known Limitations & Reviewer Checklist

### 7.1 Known Limitations
- **Absence of lattice/C2PA ≠ proof of human authorship:** Aliasing-suppressed models (e.g., Google Lyria, Producer.ai, DiffRhythm) pass spike checks. Stage 1D covers Lyria, but it is exploratory and tested on only 6 tracks. In addition, social-media/platform re-encoding typically strips C2PA metadata.
- **Stage 1B lone-peak false positives (fixed 2026-12-22):** Rule 2 graded 4 of 17 human items `Strong Suspect` (`Jeff Mills` at 5512.5 Hz, three excerpts of one Tchaikovsky album at 8 kHz), so it is now off by default (`ART_SINGLE_RULE=false`). After the fix, 0 of 17 are flagged and Suno verdicts are unchanged. The cost: **a generator that leaves only one fixed peak is not caught by 1B.** The 30-sample cache holds no `1B`/`1D` measurements, so "0/9 human FPR" does not validate those stages.
- **Borderline human track (2026-12-22):** The human track `trusted` passes as an original, but its Opus-128k version became `Weak Suspect` (1A `6/8` segments) and its 125 BPM speed-changed version became `Unknown Lattice` (Stage 2 score `2.07`). Check borderline 1A-only and Stage 2-only verdicts by hand.
- **Stage 1D limits (exploratory):** Lyria tracks whose beat lands on 25 Hz (such as 125 BPM) and speed-changed Lyria tracks are missed. Clips under 90 s are a weak spot. See §4.1.3.
- **Local vs. server C2PA verification:** [dashboard.html](./dashboard.html) parses manifest structure and claims locally; cryptographic signature & CA trust-list verification must be performed server-side in production.
- **Stage 1B resonant-tone FP risk:** One 2012 acoustic human track (`St_Acou_1`) triggered `1B` at `3000 Hz (+7.32 dB, 8/8)` due to sustained harmonic resonance (mitigated by `1A` drone quarantine in that instance).
- **Adversarial micro-modulation:** Full-band time-varying pitch/delay wobble (`≥ ±0.20%`) smears narrow lines beyond the static-speed assumption of `lattice.py`.
- **Harmonic spacing collisions:** Integer multiples of catalog spacings (e.g., `EnCodec 600 Hz = 3 × Suno 200 Hz`) match Stage 1A under the first registered catalog entry.

### 7.2 Reviewer Checklist (using [dashboard.html](./dashboard.html))
1. [ ] Open [dashboard.html](./dashboard.html) and verify default KPIs (`11/11`, `0/9`, `6/8`, `2/2`).
2. [ ] Lower `SEG_Q25` (`1.5 → 1.0`) to observe where human track `trusted` flips to `Weak Suspect` and pick an acceptable policy margin.
3. [ ] Upload representative **human tracks** (including electronic/drone/minimalist piano) and **non-Suno AI tracks**, comparing Stage 0 C2PA toggle, `USE_STAGE1B` / `USE_STAGE1D` toggles.
4. [ ] Listen to samples in [robustness_samples](./robustness_samples) (especially `B_3-24k_0.20pct.flac`) to evaluate distortion vs. evasion tradeoffs.
5. [ ] Click **CLI 명령어 복사 (Copy CLI Command)** to export agreed acoustic thresholds to [lattice.py](./lattice.py).
