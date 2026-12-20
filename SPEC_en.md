# Spectral Lattice-Based AI-Generated Music Detection Solution Specification

> **Target Audience:** Non-technical reviewers including Product Managers (PMs), Policy & Legal teams, and Operations/Moderation specialists  
> **Reference Version:** 2026-12-18 Validation Statistics (30 tracks) & `lattice.py` 2-Stage Pipeline

---

## 1. Document Overview

### 1.1 Purpose
This specification document explains the **operating principles, 2-stage decision criteria, tunable decision parameters, 30-track benchmark results, and operational considerations** of the AI-generated music detection solution based on **spectral lattice fingerprints**. It is designed to help non-technical stakeholders easily understand the system and make informed policy decisions.

### 1.2 Key Features
- **Explainable Signal Processing (Not a Black-Box AI Model):** Instead of outputting an opaque "AI vs. Human" probability, it provides transparent, quantifiable metrics showing *at which frequency interval and how consistently* spectral artifacts appear.
- **2-Stage Hybrid Detection Architecture:** It first inspects the track for known generator fingerprints (e.g., Suno) with high precision. If no known match is found, it scans the full frequency range to detect footprints of new (unknown) generators.
- **Real-Time Policy Simulation:** Without re-analyzing audio files, reviewers can adjust decision thresholds (parameters) and **immediately observe how detection rates and false-positive rates change across the 30-track validation dataset**.

### 1.3 Related Files
| Filename | Role |
|---|---|
| [lattice.py](./lattice.py) | Core detection engine (Python CLI). Audio measurement (`measure`) and decision (`decide`) logic are decoupled. |
| [lattice_stats_cache.json](./lattice_stats_cache.json) | Cached measurement statistics for **30 benchmark tracks** (real AI, human, synthetic injections, and drones). |
| [dashboard.html](./dashboard.html) | Zero-install local test dashboard that runs directly in the browser (audio upload, charts, parameter simulation). |
| [SPEC_EN.md](./SPEC_EN.md) | This document (specification for principles, decision rules, and parameter review). |

---

## 2. Detection Principles (Non-Technical Explanation)

### 2.1 The "Evenly Spaced Comb Pattern" Left in AI-Generated Audio
AI music generators (neural audio decoders) perform **upsampling** to expand low-resolution internal representations into high-resolution 44.1 kHz or 48 kHz audio that humans listen to.

By analogy, this is similar to **faint grid lines or staircase patterns appearing at regular intervals when enlarging a digital image**. In audio, faint tonal lines (spectral lines) emerge at integer multiples ($D, 2D, 3D, \dots$) of a specific fundamental frequency spacing $D$.

- Although nearly inaudible to the human ear, frequency analysis reveals that these lines remain **fixed at a constant interval throughout the entire track, regardless of melody, lyrics, or mood**.
- For example, Suno samples collected in Nov–Dec 2026 exhibited a lattice fingerprint at **200 Hz intervals**.

### 2.2 Five Safeguards Against Normal Music & Codec Artifacts
To avoid misclassifying musical harmonics or MP3/AAC compression artifacts as AI, the following five safeguards are applied:

1. **High-Frequency Focus (`3,000 Hz` and above):** Avoids the low-to-mid frequency range where human instrument fundamentals and strong harmonics reside, inspecting only the **high-frequency band (3,000 Hz+)** where decoder fingerprints stand out more clearly.
2. **Background (Envelope) Removal:** Subtracts the track's smooth overall volume curve (spectral envelope), leaving only **very narrow, sharp peaks (residuals)** rising above the background.
3. **Full-Track Consistency Check (8-Segment Split):** Brief, accidental peaks from cymbals or electronic sounds are not AI fingerprints. The track is divided into **8 segments** to verify whether the exact same lattice persists across nearly all segments.
4. **Speed & Pitch Modification Tolerance ($\pm 10\%$ Search):** If someone slightly speeds up, slows down, or pitch-shifts a track to evade detection, the entire lattice shifts proportionally. The engine searches within **0.90x to 1.10x** of the base spacing to catch modified tracks.
5. **Automatic Codec Cutoff Exclusion & Drone Isolation:**
   - Lossy compression (MP3, AAC, etc.) cuts off frequencies above a certain point and leaves residual noise. The first point where average energy drops by **40 dB or more** below the reference band is set as the upper effective bandwidth limit, and everything above it is ignored.
   - Real musical **drones (sustained tones)** from synthesizers or electronic music densely fill the lattice even in low frequencies; these are isolated and routed to the **`Manual Review`** tier.

---

## 3. 2-Stage Decision Pipeline & 5 Verdict Tiers

### 3.1 Overall Decision Flow

```mermaid
flowchart TD
    A["Audio Input & Spectral Measurement"] --> B["Stage 1: Known Generator Catalog Test (e.g., Suno 200Hz, Speed ±10%)"]
    B --> C{"Rule 1 Consistent Segments Met OR Rule 2 Bottom 25% Met?"}
    C -- "Yes" --> D{"High Low-Band (300–3,000Hz) Lattice Fill Rate? (Possible Drone)"}
    D -- "Yes" --> G_MANUAL["Manual Review (Isolated as Possible Drone)"]
    D -- "No" --> E{"Estimated Speed Hits Search Boundary (±10% Edge)?"}
    E -- "No" --> F{"Segment z Median >= Strong Suspicion Threshold?"}
    F -- "Yes" --> G_STRONG["Strong Suspicion"]
    F -- "No" --> G_WEAK["Weak Suspicion"]
    E -- "Yes (Cannot Pinpoint Generator)" --> H["Stage 2: Unknown Lattice Full-Range Scan (100–6,000Hz)"]
    C -- "No" --> H
    H --> I{"Significance Score >= Threshold? (Bonferroni-corrected p < 0.01)"}
    I -- "No" --> G_PASS["Pass (No Lattice / Inconclusive)"]
    I -- "Yes" --> J{"High Low-Band (300–3,000Hz) Lattice Fill Rate? (Possible Drone)"}
    J -- "Yes" --> G_MANUAL
    J -- "No" --> G_UNK["Unknown Lattice (New Generator Candidate)"]
```

### 3.2 Definitions of the 5 Verdict Tiers & Recommended Actions

| Verdict Tier | Meaning | Trigger Condition (Summary) | Recommended Operational Action |
|---|---|---|---|
| **Strong Suspicion** | A known generator's (e.g., Suno) lattice is very clearly and consistently detected throughout the track. | Stage 1 criteria met + Normal speed range + Not a drone + Segment median $\ge$ `STRONG_MED` | Priority review, enforcement consideration, or request proof of creation (e.g., original DAW project files). |
| **Weak Suspicion** | A known generator's lattice is consistently present, but the signal is weakened by mastering/mixing. | Stage 1 criteria met + Normal speed range + Not a drone + Segment median $<$ `STRONG_MED` | Request creator clarification or conduct secondary review (listening test + metadata check). |
| **Unknown Lattice** | A regular lattice at an **uncataloged spacing** is detected strongly enough to rule out random chance. | Stage 1 negative + Stage 2 significance score $\ge$ `SCORE_FLAG` + Not a drone | Investigate as a new AI generator candidate and verify manually (consider adding to catalog if confirmed). |
| **Manual Review** | A clear lattice exists, but it **fills the low band (300–3,000 Hz)**, strongly suggesting a real sustained instrument/drone. | Stage 1 or 2 positive + Low-band coverage $\ge$ `DRONE_COV` & Lattice points $\ge$ `DRONE_MIN_PTS` | **Do not auto-penalize.** Have a reviewer listen directly to confirm whether it is electronic music/drone. |
| **Pass** | No statistically significant lattice was found. | Below thresholds in both Stage 1 and Stage 2 | Process normally (**Note:** Absence of a lattice is **not proof of human creation**). |

> **Important Notice:** **`Pass` does NOT guarantee that a track was made by a human.** Because this solution detects the *presence* of lattice fingerprints, AI-generated audio without a lattice or heavily diluted by post-processing may be classified as `Pass`.

---

## 4. Detailed Decision Criteria (Rules & Rationale)

The core metric used in decisions, **z-score**, measures *"how many standard deviations higher the true lattice positions stand out compared to shifted (off-grid) positions in the same track."* Higher values indicate a lower probability of random chance.

### 4.1 Stage 1: Catalog Lattice Test (Known Generator Detection)
The track is split into 8 segments (`NSEG=8`) to compute each segment's z-score (`seg_z`). If **either** of the following two rules is met (**OR**), it becomes a Stage 1 candidate:

- **Rule ① (Consistent Segment Count):** At least **`SEG_MIN (6)`** segments satisfy `seg_z >= SEG_Z (2.0)`.
  - *Rationale:* Among 9 human tracks, the maximum was **4/8 segments**; among 11 real AI tracks, the minimum was **7/8 segments**, leaving a clear margin.
- **Rule ② (Bottom 25% Value):** The 25th percentile of the 8 segment z-scores (`seg_q25`) is at least **`SEG_Q25 (2.0)`**.
  - *Design Reason:* Rule ① is a step function where dropping 1–2 borderline segments causes sudden failure, whereas Rule ② is continuous and more reliably catches **AI tracks diluted by mastering**.
  - *Rationale:* Human max (9 tracks): **1.06**; Diluted/mastered AI: **2.48 / 2.75**; Original/modified Suno min: **3.66**.
- **Strong vs. Weak Suspicion Boundary:** If the segment z-score median (`seg_med`) is $\ge$ **`STRONG_MED (3.5)`**, it is classified as `Strong Suspicion`; otherwise `Weak Suspicion`.
  - *Rationale:* Mastered/diluted AI: **2.95–3.31** (`Weak Suspicion`); Original/modified Suno: $\ge$ **3.81** (`Strong Suspicion`).
- **Speed Boundary Exclusion (`SPEED_EDGE = 0.005`):** If the estimated speed falls within `0.005` of the search boundaries (`0.90` or `1.10`, i.e., `< 0.905` or `> 1.095`), it is treated as *"a different spacing forced to fit at the edge"* and **passed to Stage 2** without attributing it to the Stage 1 generator.

### 4.2 Stage 2: Unknown Lattice Scan (New Generator Detection)
For tracks not caught in Stage 1, the engine scans the full **100–6,000 Hz** range to test whether persistent narrow lines cluster at integer multiples of some spacing $D$ far more than expected by chance.

- **Significance Score (`SCORE_FLAG = 2.0`):** Classified as `Unknown Lattice` if $-\log_{10}(\text{Bonferroni-corrected } p\text{-value}) \ge 2.0$.
  - *Plain Explanation:* Even after strictly correcting (Bonferroni) for the chance of getting lucky across thousands of candidate spacings, the probability of this occurring by chance is **less than 1% ($p < 0.01$)**.
  - A score of `3.0` means $< 0.1\%$, and `10.0` means $< 10^{-10}$, growing exponentially more certain.
  - *Rationale:* Human max (9 tracks): **0.00**; Synthetic injection detections (EnCodec/DAC): **10.19–31.18**.

### 4.3 Common: Musical Drone (Sustained Tone) Check
Sustained tones (drones) from real instruments or synthesizers have strong fundamentals and harmonics that fill most lattice points in the **300–3,000 Hz** band. In contrast, AI decoder lattice signals are very faint and get buried under normal music in the low band.

- If there are at least **`DRONE_MIN_PTS (8)`** lattice points in the low band (300–3,000 Hz) and persistent lines are found at **`DRONE_COV (90%)`** or more of them, the track is isolated as **`Manual Review`**.
- *Rationale:* Synthetic drones (2 tracks): **100%**; Original/modified Suno: **21–69%**; Diluted AI: **7–15%**.

---

## 5. Decision Parameter Review Guide

### 5.1 8 Real-Time Tunable Decision Parameters (`DECISION_KEYS`)
These 8 values are **policy levers** that can be adjusted instantly via dashboard sliders to compare results across the 30 benchmark tracks without re-analyzing audio.

| Stage | Parameter Name (Key) | Default | Plain Explanation | **Raising** the Value | **Lowering** the Value | 30-Track Benchmark Evidence |
|---|---|---|---|---|---|---|
| Stage 1 | **Segment Consistency z** (`SEG_Z`) | `2.0` | Minimum prominence to recognize a lattice in one segment | Stricter (fewer consistent segments, FP $\downarrow$, FN $\uparrow$) | Looser (catches diluted AI $\uparrow$, FP $\uparrow$) | At default: Human max 4/8, AI min 7/8 |
| Stage 1 | **Min Consistent Segments** (`SEG_MIN`) | `6` | Rule ①: Minimum segments (out of 8) showing the lattice | Stricter (only 7–8 segment tracks detected) | More sensitive (catches tracks with weaker sections) | Human max 4, AI min 7 (0 FP even at 5) |
| Stage 1 | **Segment z 25th Percentile** (`SEG_Q25`) | `2.0` | Rule ②: Lower bound for bottom 25% z-score (OR with Rule ①) | Stricter (may miss diluted/mastered AI) | More sensitive (diluted AI $\uparrow$, human FP risk $\uparrow$) | Human max 1.06, diluted AI 2.48/2.75 (0 FP even at `1.5`) |
| Stage 1 | **Strong/Weak Boundary** (`STRONG_MED`) | `3.5` | Segment z median $\ge$ this $\rightarrow$ `Strong`, else `Weak` | Fewer `Strong`, more `Weak` (cautious tiering) | More `Strong` (borderline tracks escalated) | Diluted AI 2.95–3.31, Suno orig/mod $\ge$ 3.81 |
| Stage 1 | **Speed Edge Margin** (`SPEED_EDGE`) | `0.005` | Exclude from Stage 1 if speed is within this margin of 0.90/1.10 | Routes more edge-case tracks to Stage 2 | Higher risk of forced-fit tracks triggering Stage 1 | Safely routes 220 Hz drone (1.0999) to Stage 2 |
| Stage 2 | **Unknown Lattice Score** (`SCORE_FLAG`) | `2.0` | Lower bound for $-\log_{10}(\text{corr. } p)$ (`2.0` = $p < 1\%$) | Flags only highly certain new lattices (FP $\downarrow$) | Catches weaker new candidates (review volume $\uparrow$) | Human max 0.00, synthetic detections 10.19–31.18 |
| Drone | **Low-Band Coverage** (`DRONE_COV`) | `0.9` (`90%`) | Low-band (300–3,000 Hz) lattice fill ratio threshold | Harder to isolate as drone | Higher risk of normal AI falling into `Manual Review` | Synthetic drones 100%, Suno orig max 69% |
| Drone | **Min Drone Lattice Points** (`DRONE_MIN_PTS`) | `8` | Skip drone check if low-band has fewer lattice points | Prevents false drone labels on wide-spaced lattices | Wide spacings with few points may falsely trigger drone | 200–220 Hz has 12–14 pts; 600–689 Hz has 4–5 pts |

### 5.2 Recommended Presets by Operational Policy
You can compare these three presets directly from the top-left of the dashboard:

| Preset | Key Changes (vs. Default) | Recommended Use Case | Expected Effect & Trade-offs |
|---|---|---|---|
| **Default (Balanced)** | `SEG_Z=2.0`, `SEG_MIN=6`, `SEG_Q25=2.0`, `STRONG_MED=3.5`, `SCORE_FLAG=2.0` | General monitoring & 1st-pass automated triage | On 30 tracks: Real AI 11/11 (100%), Human FP 0/9 (0%), Drone isolation 2/2 (100%) |
| **Sensitive (Diluted AI)** | `SEG_Z=1.8`, `SEG_MIN=5`, `SEG_Q25=1.5`, `SCORE_FLAG=1.5` | Soft policies like **requesting creator clarification** (low cost per FP) | Better at catching heavily mastered/mixed AI, but narrows the safety margin against human tracks (e.g., `trusted`) |
| **Conservative (Min FP)** | `SEG_Z=2.2`, `SEG_MIN=7`, `SEG_Q25=2.5`, `STRONG_MED=4.0`, `SCORE_FLAG=5.0` | High-stakes policies (**immediate takedown, payout hold, legal action**) | Strongly flags only clear originals/light edits; some diluted AI may pass or drop to `Weak Suspicion` |

### 5.3 Analysis Parameters (Advanced — Requires Re-Measurement)
These parameters govern the `measure()` stage where audio is read and spectra are computed. **Keep defaults during policy review**; changing them requires re-measuring the audio files rather than updating the 30-track cache in real time.

| Parameter | Default | Non-Technical Summary |
|---|---|---|
| `NFFT` / `HOP` | `16384` / `8192` | Frequency resolution (~2.7–2.9 Hz per bin) and 50% overlap step size |
| `QUIET_PCT` | `30` | Excludes the quietest 30% of frames (silence, fades) from analysis |
| `ENV_BINS` | `41` | Smoothing window for background envelope (~115 Hz) to isolate narrow lattice lines |
| `NSEG` | `8` | Number of segments used to verify full-track consistency |
| `F_LO` | `3000.0` Hz | Lower frequency bound for lattice inspection (avoids instrument harmonics) |
| `BW_DROP_DB` | `40.0` dB | Drop threshold to auto-detect codec low-pass cutoff (50 dB risks MP3 residue) |
| `CATALOG` | `{"Suno (2026-11~12 samples)": 200.0}` | Known AI generators and their base lattice spacings (Hz) for Stage 1 |
| `SPEED_MIN` / `SPEED_MAX` | `0.90` / `1.10` | Speed/pitch modification search range ($\pm 10\%$) |
| `LINE_DB` / `MIN_SEG_FRAC` | `2.0` dB / `0.625` | Criteria for a "persistent line" in Stage 2 (+2 dB over envelope, $\ge 5/8$ segments) |
| `D_MIN` / `D_MAX` | `100.0` / `6000.0` Hz | Unknown lattice spacing search range in Stage 2 |
| `TOL_BINS` / `MIN_MATCH` | `1.5` bins / `5` lines | Position tolerance (~$\pm 4$ Hz) and minimum matched lines required |
| `DRONE_BAND` | `(300.0, 3000.0)` Hz | Low-frequency band used for musical drone detection |

---

## 6. 30-Track Benchmark Summary (Default Parameters)

> **Note:** [lattice_stats_cache.json](./lattice_stats_cache.json) contains **30 tracks**: 11 real AI, 9 human, 8 synthetic injections, and 2 synthetic drones.

### 6.1 Results by Group
| Validation Group | Count | Verdict Results | Key Metric Ranges |
|---|---|---|---|
| **Real AI — Suno Original** | 3 | **3 / 3 `Strong Suspicion`** | Segments `8/8`, `q25` 5.14–7.84, `med` 5.35–8.71 |
| **Real AI — Suno Modified** (Pitch/Speed/Tempo/AAC/MP3) | 6 | **6 / 6 `Strong Suspicion`** | Segments `8/8`, `q25` 3.66–7.44, `med` 3.81–7.83, speed auto-tracked |
| **Real AI — Mastered/Diluted** (`꿈꾸던어른`, `KageBow`) | 2 | **2 / 2 `Weak Suspicion`** | Segments `7–8/8`, `q25` 2.48–2.75, `med` 2.95–3.31 (Stage 2: 0.00) |
| **Human Original + Codec Re-encoded** (`Opus`, `MP3`) | 9 | **9 / 9 `Pass` (0% FP)** | Max segments `4/8`, max `q25` `1.06`, max Stage 2 `0.00` |
| **Synthetic Injection** (EnCodec 600Hz, DAC 689Hz at -30/-40dB) | 8 | **6 / 8 Detected** (`Strong` 2, `Weak` 1, `Unknown` 3, `Pass` 2) | `-30 dB`: 4/4 detected; `-40 dB`: 2/4 detected (2 `trusted` -40 dB passed) |
| **Synthetic Drone** (220Hz sustained tone at -20dB) | 2 | **2 / 2 `Manual Review` Isolated** | Low-band coverage **100%** (12/12 points) |

### 6.2 Key Takeaways for Reviewers
1. **Clear Separation from Human Audio:** At default settings, the highest-scoring human track is `trusted` (`4/8` segments, `q25=1.06`), leaving a **substantial margin** below the weakest real AI track (`KageBow - Pioneer`, `8/8` segments, `q25=2.48`).
2. **Resilience to Edits & Codecs:** Tracks with `+2%` pitch shift, `-5%`/`+7%` speed change, `+6%` tempo change, AAC 160k, and MP3 128k re-encoding were all reliably detected as **`Strong Suspicion`**.
3. **Stage 2 Unknown Lattice Effectiveness:** Uncataloged **DAC 689 Hz** injections were accurately flagged as `Unknown Lattice` with scores of `10.40–31.18`.
4. **Drone False-Positive Prevention:** Both tracks containing strong 220 Hz sustained tones were isolated as `Manual Review`, preventing automated false positives.

---

## 7. Limitations & Operational Review Checklist

### 7.1 Known Limitations
- **No Lattice $\neq$ Proof of Human Creation:** AI models with different architectures, heavy mastering/noise masking, or future generators that eliminate upsampling artifacts may be classified as `Pass`.
- **Integer-Multiple Spacing Overlap:** If a new generator's lattice spacing is an exact integer multiple of a cataloged generator (e.g., `EnCodec 600 Hz = 3 × Suno 200 Hz`), it may trigger Stage 1 first and be labeled under the cataloged generator.
- **Extreme Modifications & Low Bandwidth:** Speed/pitch shifts well beyond $\pm 10\%$, or severely low-bitrate audio whose effective bandwidth drops near or below 3 kHz, will significantly reduce detection capability.
- **30-Track Baseline:** Current thresholds are calibrated on a 30-track benchmark. Production deployment requires periodic recalibration across broader genres (electronic, traditional, field recordings, etc.) and newer generator samples.

### 7.2 Reviewer Checklist (Using [dashboard.html](./dashboard.html))
1. [ ] Open [dashboard.html](./dashboard.html) in a browser and verify the default KPIs (`11/11`, `0/9`, `6/8`, `2/2`).
2. [ ] Lower `SEG_Q25` from `1.5` $\rightarrow$ `1.0` to observe the exact boundary where the human track `trusted` flips to `Weak Suspicion`, and decide the appropriate safety margin for your **clarification/enforcement policy**.
3. [ ] Upload your own **known human tracks (especially electronic/drone music)** and **test AI tracks** to inspect their verdicts and residual spectra.
4. [ ] Copy the finalized parameters using the **Copy CLI Command** button at the top of the dashboard and apply them identically to the production pipeline ([lattice.py](./lattice.py)).