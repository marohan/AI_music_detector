# Spectral Lattice AI Music Detector

An explainable, signal-processing-based AI-generated music detection solution. Instead of relying on opaque black-box neural classifiers, it detects periodic **spectral lattice fingerprints** left behind by neural audio decoder upsampling.

## Key Features

- **Explainable Signal Processing:** Outputs transparent, quantifiable metrics (segment z-scores, Bonferroni-corrected significance scores, low-band coverage) rather than an unexplainable probability score.
- **2-Stage Hybrid Pipeline:**
  - **Stage 1 (Known Generator Catalog):** High-precision inspection for known generator lattice spacings (e.g., Suno 200 Hz) with $\pm 10\%$ speed/pitch tolerance.
  - **Stage 2 (Unknown Lattice Scan):** Full-range (100–6,000 Hz) statistical scan to discover new, uncataloged AI generators.
- **Built-in Safeguards:** Automatically excludes lossy codec cutoff zones (MP3/AAC) and isolates musical sustained tones (drones) into a `Manual Review` tier to prevent false positives.
- **Interactive Local Dashboard:** Zero-install browser dashboard (`dashboard.html`) for uploading audio, inspecting residual spectra, and simulating policy thresholds in real time.

## Repository Structure

| File | Description |
|---|---|
| `lattice.py` | Core Python CLI detection engine with decoupled measurement (`measure`) and decision (`decide`) logic. |
| `lattice_stats_cache.json` | Cached measurement statistics for the 30-track validation benchmark (real AI, human, synthetic injections, and drones). |
| `dashboard.html` | Standalone browser-based test dashboard for audio analysis and real-time parameter simulation. |
| `SPEC_EN.md` | Detailed English specification (principles, 5 verdict tiers, parameter guide, and operational checklist). |
| `SPEC.md` | Detailed Korean specification (한국어 명세서). |

## Verdict Tiers

| Verdict | Meaning |
|---|---|
| **Strong Suspicion** | Known generator lattice clearly and consistently detected across the track. |
| **Weak Suspicion** | Known generator lattice detected, but weakened by mastering or mixing. |
| **Unknown Lattice** | Statistically significant ($p < 0.01$, Bonferroni-corrected) uncataloged lattice detected. |
| **Manual Review** | Lattice detected, but high low-band (300–3,000 Hz) fill rate indicates a likely musical drone/synth. |
| **Pass** | No statistically significant lattice detected *(Note: not proof of human creation)*. |

## Benchmark Summary (30 Tracks, Default Settings)

| Validation Group | Count | Result |
|---|---|---|
| Real AI — Suno Original | 3 | **3 / 3** `Strong Suspicion` |
| Real AI — Suno Modified (Pitch/Speed/Tempo/AAC/MP3) | 6 | **6 / 6** `Strong Suspicion` |
| Real AI — Mastered / Diluted | 2 | **2 / 2** `Weak Suspicion` |
| Human Original + Codec Re-encoded (Opus, MP3) | 9 | **9 / 9** `Pass` (**0% False Positives**) |
| Synthetic Injection (EnCodec 600 Hz, DAC 689 Hz at -30/-40 dB) | 8 | **6 / 8** Detected (4/4 at -30 dB, 2/4 at -40 dB) |
| Synthetic Drone (220 Hz sustained tone at -20 dB) | 2 | **2 / 2** `Manual Review` (Isolated) |

## Quick Start

### 1. Interactive Dashboard (No Installation Required)
Open `dashboard.html` directly in any modern web browser to:
- Explore the 30-track benchmark KPIs.
- Adjust the 8 decision parameters (`SEG_Z`, `SEG_MIN`, `SEG_Q25`, `STRONG_MED`, `SPEED_EDGE`, `SCORE_FLAG`, `DRONE_COV`, `DRONE_MIN_PTS`) or switch between **Balanced**, **Sensitive**, and **Conservative** presets.
- Upload local audio files to inspect their residual spectra and verdicts.
- Copy the corresponding CLI command for production use.

### 2. CLI Engine
Run `lattice.py` directly on your audio files using Python (refer to the dashboard's **Copy CLI Command** button for exact flag syntax matching your chosen policy preset).

## Documentation

For a complete non-technical explanation of the detection principles, decision rules, parameter tuning guide, and known limitations, please read:
- **English:** [SPEC_EN.md](./SPEC_EN.md)
- **Korean:** [SPEC.md](./SPEC.md)

## Limitations

- **Absence of a lattice is not proof of human authorship.** Different AI architectures, heavy mastering/masking, or future upsampling-free decoders may return `Pass`.
- **Integer-multiple overlap:** A new generator whose spacing is an integer multiple of a cataloged generator (e.g., 600 Hz vs. 200 Hz) may match Stage 1 first.
- **Extreme modifications:** Speed/pitch shifts well beyond $\pm 10\%$ or severe low-pass filtering ($\le 3\text{ kHz}$) reduce detection sensitivity.