# Spectral Lattice & C2PA AI Music Detector

An explainable, multi-layer AI-generated music detection toolkit combining **Stage 0 C2PA Content Credentials inspection**, **parallel Stage 1A (spectral lattice) ‖ Stage 1B (iSTFT/upsampling decoder artifacts)**, **Stage 2 unknown lattice scanning**, and an exploratory **Stage 1D codec frame-rate check** (`lattice.py`), shipped with a **zero-dependency offline HTML dashboard** (`dashboard.html`).

- **Specification (KO / EN):** [SPEC.md](./SPEC.md) · [SPEC_eng.md](./SPEC_eng.md)
- **Multi-Model Comparison:** [MODEL_MATRIX.md](./MODEL_MATRIX.md)
- **Modulation Robustness Study:** [ROBUSTNESS_REPORT.md](./ROBUSTNESS_REPORT.md)

---

## Features

- **Zero-Dependency Local Dashboard ([dashboard.html](./dashboard.html)):** Opens directly via `file://` with no build step, server, or external CDN. Decodes audio via Web Audio API and runs analysis inside a Web Worker.
- **Stage 0 C2PA Inspector (dashboard and CLI):** Parses ISO/IEC 19566-5 JUMBF boxes, RFC 8949 CBOR claims/assertions, and X.509 issuer names inside MP3, M4A, WAV, and FLAC files—catching aliasing-suppressed models such as **Google Lyria** (`SynthID`) and **Producer.ai** (`producer_ai 1.0.0`) even when no acoustic spike is present.
- **Parallel Stage 1A ‖ 1B & Stage 2 Forensics ([lattice.py](./lattice.py)):** Combines known-catalog lattice search (`Suno 200 Hz`, `±10%` speed) **in parallel (OR)** with **Stage 1B iSTFT/upsampling decoder artifact detection** (Liu & Liu, arXiv:2609.32050 §3.1.2 — 15 canonical `3–18 kHz` candidates + LFCC summary), musical drone quarantine (`300–3,000 Hz`), and Bonferroni-corrected Stage 2 scanning (`100–6,000 Hz`).
- **Stage 1D Codec Frame-Rate Check (exploratory):** When every other stage finds nothing, tests high-band loudness for a 25 Hz periodicity that tempo does not explain (50 Hz is shown for reference only, because the Opus codec also produces it). Capped at `Weak Suspect`. Measured on 6 Lyria tracks (5 / 6 detected, 15.7–55.5×; three generated via Producer.ai) and 17 human items (max 5.5×, 0 false positives); see [SPEC_eng.md §4.1.3](./SPEC_eng.md) for limits.
- **Live Policy Simulation:** Adjust all **17 acoustic decision parameters** (`DECISION_KEYS`), switch presets (`Default`, `Sensitive`, `Conservative`), or toggle Stage 0 C2PA, Stage 1B (`USE_STAGE1B`), its lone-peak rule (`ART_SINGLE_RULE`), and Stage 1D (`USE_STAGE1D`) to immediately re-evaluate uploaded tracks and all 30 benchmark samples.
- **JSON Cache Compatibility:** Export/import pure `lattice.py --decide-only` JSON caches and copy exact CLI `--set` flags directly from the dashboard.

---

## Quick Start

### 1. Local HTML Dashboard (Recommended, Zero Install)
Open [dashboard.html](./dashboard.html) in any modern browser (Chrome, Edge, Safari, Firefox):
```bash
open dashboard.html   # macOS
```
1. Drag and drop any `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.opus`, `.aac`, or `.webm` file.
2. Inspect the pipeline flow bar, C2PA details card, Stage 1D card (why a 25 Hz line was accepted or excluded), interactive residual spectrum overlay, 8-segment `seg_z` consistency chart, and 30-sample scatter comparison.
3. Tune decision sliders or toggle **0단계 C2PA AI 선언 우선 판정** in the left sidebar.

### 2. Python CLI (`lattice.py`)
Requires **Python 3.9+**, `numpy`, `scipy`, and `ffmpeg`/`ffprobe` on `PATH`:
```bash
# Analyze audio file(s)
python3 lattice.py path/to/song1.mp3 path/to/song2.m4a

# Override decision parameters (e.g., disable parallel Stage 1B)
python3 lattice.py --set SEG_Q25=1.5 --set STRONG_MED=3.0 --set USE_STAGE1B=false song.mp3

# Ignore C2PA declarations and show the acoustic verdict only
python3 lattice.py --set USE_STAGE0=false song.mp3

# Output stats + verdict as JSON
python3 lattice.py --json song.mp3

# Instant re-judgment from cached stats (no audio re-decoding)
python3 lattice.py --decide-only lattice_stats_cache.json --set SEG_Q25=1.5
```

---

## Detection Pipeline

```mermaid
flowchart TD
    A["Audio File"] --> S0{"Stage 0: C2PA AI Claim?"}
    S0 -- "Yes & ON" --> G0["C2PA AI Confirmed"]
    S0 -- "No / OFF" --> S1A["Stage 1A: Known Catalog (Suno 200 Hz, ±10%)"]
    S0 -- "No / OFF" --> S1B["Stage 1B: iSTFT/Upsampling (arXiv:2609.32050)"]
    S1A --> OR{"1A OR 1B Triggered?"}
    S1B --> OR
    OR -- "Yes" --> D{"1A Low-band Drone? (300–3,000 Hz)"}
    D -- "Yes" --> GM["Manual Review"]
    D -- "No" --> E{"Speed near edge? (1A only)"}
    E -- "No" --> G1["Strong / Weak Suspect (1A · 1B · 1A+1B)"]
    E -- "Yes" --> S2["Stage 2: Unknown Lattice Scan (100–6,000 Hz)"]
    OR -- "No" --> S2
    S2 --> F{"Score ≥ SCORE_FLAG? (Bonferroni p < 0.01)"}
    F -- "No" --> S1D{"Stage 1D: 25 Hz codec periodicity?"}
    S1D -- "Yes" --> GW["Weak Suspect (1D)"]
    S1D -- "No" --> GP["Pass (inconclusive)"]
    F -- "Yes" --> D2{"Low-band Drone?"}
    D2 -- "Yes" --> GM
    D2 -- "No" --> GU["Unknown Lattice"]
```

| Grade (UI Label) | Stage | Summary |
|---|---:|---|
| **C2PA AI Confirmed** (`C2PA AI 확인`) | 0 | Embedded C2PA manifest declares AI-generated media (`trainedAlgorithmicMedia`, etc.) |
| **Strong Suspect** (`강한 의심`) | 1 (`1A`·`1B`·`1A+1B`) | Strong catalog lattice (`seg_med ≥ STRONG_MED`) or `1B` match with a strong peak / ≥ 3 peaks |
| **Weak Suspect** (`약한 의심`) | 1 (`1A`·`1B`·`1A+1B`·`1D`) | Diluted catalog lattice (`seg_med < STRONG_MED`) or `1B` 2-peak match, or `1D` when nothing else fires |
| **Unknown Lattice** (`미지 격자`) | 2 | Statistically significant unseen periodic spacing (`score ≥ SCORE_FLAG`) |
| **Manual Review** (`수동검토`) | Shared | Heavy low-band coverage (`300–3,000 Hz ≥ 90%`) suggesting a musical drone |
| **Pass** (`통과`) | 2 | No C2PA AI declaration, lattice, decoder spike, or codec periodicity found (not proof of human creation) |

---

## Validation & Experimental Highlights

- **30-Sample Acoustic Benchmark ([lattice_stats_cache.json](./lattice_stats_cache.json), default thresholds):**
  - Real AI (Suno original / modified / mastered / diluted): **11 / 11 detected (100%)** — 9 Strong, 2 Weak
  - Human + codec re-encoded (Opus / MP3): **9 / 9 Pass (0% FPR)** — max `4/8` segments, max `seg_q25 = 1.06`
  - Synthetic neural-codec injections (EnCodec `600 Hz`, DAC `689 Hz`): **6 / 8 detected** (`-30 dB`: 4/4, `-40 dB`: 2/4)
  - Synthetic musical drones (`220 Hz`, `-20 dB`): **2 / 2 quarantined as `Manual Review`**
- **Non-Suno Real AI & Stage 1B Findings ([MODEL_MATRIX.md](./MODEL_MATRIX.md)):**
  - **Google Lyria** MP3 ×6 (three with Google C2PA, three generated via Producer.ai with `producer_ai 1.0.0`) were all caught by **Stage 0 C2PA**. With C2PA ignored, `1A`, `1B`, and Stage 2 miss all six, and **Stage 1D** flags five as `Weak Suspect` (`ai_3` is missed).
  - **Human electronic** track at ~124.9 BPM (Avicii, `Hey Brother`): `Pass` at every stage, despite a beat line at 24.97 Hz.
  - **Suno v6** M4A triggered **Stage 0 C2PA** + **`Strong Suspect (1A+1B)`** (`1A z = 7.56, 8/8`, `1B 8 kHz +7.57 dB / 8/8`, `Stage 2 34.14`).
- **Non-Stationary Modulation Robustness ([ROBUSTNESS_REPORT.md](./ROBUSTNESS_REPORT.md)):**
  - Warping **`3–16 kHz` only** failed to fully evade the default detector up to `±1.50%` (`LSD = 7.08 dB`) because untouched `16–20.5 kHz` lines sustained Stage 2 (`score = 3.73`).
  - Warping the **full `3–24 kHz` band** bypassed all three presets starting at **`±0.20%`** (`±3.46 cents`, `±0.86 ms` delay, `LSD = 3.06 dB`).

---

## Repository Structure

```text
.
├── lattice.py                 # Stage 0, 1A‖1B, 2, 1D detector (Python CLI)
├── lattice_stats_cache.json   # 30-sample benchmark statistics cache
├── dashboard.html             # Self-contained offline HTML dashboard (Stages 0, 1A‖1B, 2, 1D)
├── SPEC.md                    # Specification for non-technical reviewers (Korean)
├── SPEC_eng.md                # Specification for non-technical reviewers (English)
├── MODEL_MATRIX.md            # Multi-model detection matrix (9 models: measured vs. literature)
├── ROBUSTNESS_REPORT.md       # 3–16 kHz vs. 3–24 kHz non-stationary modulation study
├── robustness_samples/        # 6 representative lossless FLAC audio samples (~260 MB total)
└── README.md                  # Repository overview
```

> **GitHub Upload Tip:** Avoid committing `.DS_Store`. Because `robustness_samples/*.flac` totals ~260 MB (~43–44 MB per file), consider using [Git LFS](https://git-lfs.com/) or hosting the `.flac` samples in **GitHub Releases** instead of pushing them as regular Git blobs.

---

## Limitations & Responsible Use

- **`Pass` does not prove human authorship.** Aliasing-suppressed AI generators (e.g., Google Lyria, Producer.ai, DiffRhythm) and heavily mastered or modulated audio can pass acoustic spike checks.
- **Stage 1B lone-peak false positives (fixed 2026-12-22):** Rule 2 graded 4 of 17 human items `Strong Suspect` (`Jeff Mills` at 5512.5 Hz, three excerpts of one Tchaikovsky album at 8 kHz), so it is now off by default (`ART_SINGLE_RULE=false`). After the fix, 0 of 17 are flagged and Suno verdicts are unchanged. The cost: **a generator that leaves only one fixed peak is not caught by 1B.** The 30-sample cache holds no `1B`/`1D` measurements, so "0/9 human FPR" does not validate those stages.
- **Stage 1D is exploratory.** Its rules were set on the same 6 Lyria tracks and 17 human items it is reported on. Samples modified to exactly 125 BPM were not detected (0 / 4 Lyria tracks), because the beat lands on 25 Hz; speed-changed tracks are missed too, and clips under 90 s are a weak spot.
- **Borderline human tracks can still be flagged by 1A or Stage 2.** One human track that passes as an original became `Weak Suspect` (1A) after Opus-128k encoding and `Unknown Lattice` after a speed change to 125 BPM.
- **Browser C2PA parsing is structural only.** Production deployments should verify cryptographic signatures and CA trust chains server-side.
- **Single-layer detectors are vulnerable to dedicated evasion.** Combine provenance checks (C2PA / official watermark APIs like SynthID), spectral forensics, and human review workflows before taking high-stakes enforcement actions.
