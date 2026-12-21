# Spectral Lattice & C2PA AI Music Detector

An explainable, multi-layer AI-generated music detection toolkit combining **Stage 0 C2PA Content Credentials inspection** with **Stages 1–2 spectral lattice forensics** (`lattice.py`), shipped with a **zero-dependency offline HTML dashboard** (`dashboard.html`) and a **30-sample benchmark dataset**.

- **Specification (KO / EN):** [SPEC.md](./SPEC.md) · [SPEC_eng.md](./SPEC_eng.md)
- **Multi-Model Comparison:** [MODEL_MATRIX.md](./MODEL_MATRIX.md)
- **Modulation Robustness Study:** [ROBUSTNESS_REPORT.md](./ROBUSTNESS_REPORT.md)

---

## Features

- **Zero-Dependency Local Dashboard ([dashboard.html](./dashboard.html)):** Opens directly via `file://` with no build step, server, or external CDN. Decodes audio via Web Audio API and runs analysis inside a Web Worker.
- **Stage 0 C2PA Inspector (Pure JS):** Parses ISO/IEC 19566-5 JUMBF boxes, RFC 8949 CBOR claims/assertions, and X.509 issuer names inside MP3, M4A, WAV, and FLAC files—catching aliasing-suppressed models such as **Google Lyria** (`SynthID` + `trainedAlgorithmicMedia`) even when no acoustic lattice is present.
- **Stages 1–2 Spectral Lattice Forensics ([lattice.py](./lattice.py)):** Detects neural decoder upsampling artifacts across a `±10%` speed/pitch search range (Stage 1 catalog), isolates musical drones (`300–3,000 Hz` low-band coverage), and performs Bonferroni-corrected Poisson scanning across `100–6,000 Hz` for unseen generators (Stage 2).
- **Live Policy Simulation:** Adjust all 8 acoustic decision parameters (`DECISION_KEYS`), switch presets (`Default`, `Sensitive`, `Conservative`), or toggle Stage 0 C2PA priority to immediately re-evaluate uploaded tracks and all 30 benchmark samples.
- **JSON Cache Compatibility:** Export/import pure `lattice.py --decide-only` JSON caches and copy exact CLI `--set` flags directly from the dashboard.

---

## Quick Start

### 1. Local HTML Dashboard (Recommended, Zero Install)
Open [dashboard.html](./dashboard.html) in any modern browser (Chrome, Edge, Safari, Firefox):
```bash
open dashboard.html   # macOS
```
1. Drag and drop any `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.opus`, `.aac`, or `.webm` file.
2. Inspect the 4-stage pipeline badge, C2PA details card, interactive residual spectrum overlay, 8-segment `seg_z` consistency chart, and 30-sample scatter comparison.
3. Tune decision sliders or toggle **0단계 C2PA AI 선언 우선 판정** in the left sidebar.

### 2. Python CLI (`lattice.py`)
Requires **Python 3.9+**, `numpy`, `scipy`, and `ffmpeg`/`ffprobe` on `PATH`:
```bash
# Analyze audio file(s)
python3 lattice.py path/to/song1.mp3 path/to/song2.m4a

# Override decision parameters
python3 lattice.py --set SEG_Q25=1.5 --set STRONG_MED=3.0 song.mp3

# Output stats + verdict as JSON
python3 lattice.py --json song.mp3

# Instant re-judgment from cached stats (no audio re-decoding)
python3 lattice.py --decide-only lattice_stats_cache.json --set SEG_Q25=1.5
```

---

## Detection Pipeline

```mermaid
flowchart TD
    A["Audio File"] --> S0{"Stage 0: C2PA AI Claim? (dashboard.html)"}
    S0 -- "Yes & ON" --> G0["C2PA AI Confirmed"]
    S0 -- "No / OFF" --> S1["Stage 1: Known Catalog (e.g., Suno 200 Hz, ±10%)"]
    S1 --> C{"Rule 1: n_seg ≥ SEG_MIN OR Rule 2: seg_q25 ≥ SEG_Q25"}
    C -- "Yes" --> D{"Low-band Drone? (300–3,000 Hz)"}
    D -- "Yes" --> GM["Manual Review"]
    D -- "No" --> E{"Speed near edge?"}
    E -- "No" --> G1["Strong Suspect / Weak Suspect"]
    E -- "Yes" --> S2["Stage 2: Unknown Lattice Scan (100–6,000 Hz)"]
    C -- "No" --> S2
    S2 --> F{"Score ≥ SCORE_FLAG? (Bonferroni p < 0.01)"}
    F -- "No" --> GP["Pass (inconclusive)"]
    F -- "Yes" --> D2{"Low-band Drone?"}
    D2 -- "Yes" --> GM
    D2 -- "No" --> GU["Unknown Lattice"]
```

| Grade (UI Label) | Stage | Summary |
|---|---:|---|
| **C2PA AI Confirmed** (`C2PA AI 확인`) | 0 | Embedded C2PA manifest declares AI-generated media (`trainedAlgorithmicMedia`, etc.) |
| **Strong Suspect** (`강한 의심`) | 1 | Consistent known generator lattice (`seg_med ≥ STRONG_MED`) |
| **Weak Suspect** (`약한 의심`) | 1 | Consistent but weaker/diluted known lattice (`seg_med < STRONG_MED`) |
| **Unknown Lattice** (`미지 격자`) | 2 | Statistically significant unseen periodic spacing (`score ≥ SCORE_FLAG`) |
| **Manual Review** (`수동검토`) | Shared | Heavy low-band coverage (`300–3,000 Hz ≥ 90%`) suggesting a musical drone |
| **Pass** (`통과`) | 2 | No C2PA AI declaration or significant lattice found (not proof of human creation) |

---

## Validation & Experimental Highlights

- **30-Sample Acoustic Benchmark ([lattice_stats_cache.json](./lattice_stats_cache.json), default thresholds):**
  - Real AI (Suno original / modified / mastered / diluted): **11 / 11 detected (100%)** — 9 Strong, 2 Weak
  - Human + codec re-encoded (Opus / MP3): **9 / 9 Pass (0% FPR)** — max `4/8` segments, max `seg_q25 = 1.06`
  - Synthetic neural-codec injections (EnCodec `600 Hz`, DAC `689 Hz`): **6 / 8 detected** (`-30 dB`: 4/4, `-40 dB`: 2/4)
  - Synthetic musical drones (`220 Hz`, `-20 dB`): **2 / 2 quarantined as `Manual Review`**
- **Non-Suno Real AI Finding ([MODEL_MATRIX.md](./MODEL_MATRIX.md)):**
  - **Google Generative AI / Lyria** MP3 had no detectable high-band lattice (`z = 1.93`, `1/8` segments, `score = 0.00` → missed acoustically), but Stage 0 C2PA immediately identified `Google C2PA Core Generator Library`, `trainedAlgorithmicMedia`, and `SynthID` watermark notice.
  - **Suno v6** M4A triggered **both** Stage 0 C2PA (`Suno v6`, `com.suno.fingerprint.v4`) and Stage 1 acoustic detection (`Strong Suspect`, `z = 7.58`, `8/8` segments).
- **Non-Stationary Modulation Robustness ([ROBUSTNESS_REPORT.md](./ROBUSTNESS_REPORT.md)):**
  - Warping **`3–16 kHz` only** failed to fully evade the default detector up to `±1.50%` (`LSD = 7.08 dB`) because untouched `16–20.5 kHz` lines sustained Stage 2 (`score = 3.73`).
  - Warping the **full `3–24 kHz` band** bypassed all three presets starting at **`±0.20%`** (`±3.46 cents`, `±0.86 ms` delay, `LSD = 3.06 dB`).

---

## Repository Structure

```text
.
├── lattice.py                 # Core 2-stage spectral lattice detector (Python CLI)
├── lattice_stats_cache.json   # 30-sample benchmark statistics cache
├── dashboard.html             # Self-contained offline HTML dashboard (Stage 0 C2PA + Stages 1–2)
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

- **`Pass` does not prove human authorship.** Aliasing-suppressed AI generators (e.g., Google Lyria) and heavily mastered or modulated audio can pass acoustic lattice checks.
- **Browser C2PA parsing is structural only.** Production deployments should verify cryptographic signatures and CA trust chains server-side.
- **Single-layer detectors are vulnerable to dedicated evasion.** Combine provenance checks (C2PA / official watermark APIs like SynthID), spectral forensics, and human review workflows before taking high-stakes enforcement actions.
