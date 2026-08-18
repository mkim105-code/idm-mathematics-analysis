# How Mathematics Sounds — Analysis Code

Analysis code and documentation for the article **"How Mathematics Sounds: Intelligent Dance Music, Digital Procedure, and the Measurement of Repetition"** (submitted to *Digital Scholarship in the Humanities*).

This repository contains everything needed to reproduce all eight figures and all reported measurements in the article from commercially available recordings.

## Contents

- `code/` — the complete analysis pipeline (Python, no external DSP libraries):
  - `idm_dsp.py` — shared signal-processing library (STFT, mel filterbank, MFCC, onset detection, R/S Hurst estimation)
  - `run_analysis.py` — Figures 3–4 and per-track Hurst / self-similarity / recurrence analyses
  - `make_fig1_fig2.py` — Figure 1 (waveform) and Figure 2 (spectrogram)
  - `make_fig5_fig6.py` — Figure 5 (comparative Hurst) and Figure 6 (SSM/recurrence grid)
  - `fractal_zoom.py` — Figure 7 (multi-scale self-similarity cascade; use `--two-level`)
  - `box_counting.py` — Figure 8 (box-counting fractal dimension)
- `code_docs/` — one self-contained document per figure (`figure1_code.md` … `figure8_code.md`), each including the full code and parameters used for that figure

## Requirements

- Python 3.10+ with `numpy` and `matplotlib`
- `ffmpeg` (for audio decoding)

## Audio sources

The analysed recordings are commercially available and are not redistributed here:

- Autechre, 'Flutter', *Anti EP* (Warp, 1994), analysed from the *EPs 1991–2002* remaster (Warp, 2011) — lossless
- Aphex Twin, 'Vordhosbn', *Drukqs* (Warp, 2001) — lossless
- Boards of Canada, 'Music Is Math', *Geogaddi* (Warp, 2002) — lossless

## Reproducing the figures

```bash
mkdir -p audio figs
ffmpeg -i "flutter.flac"    -ac 1 -ar 44100 audio/flutter.wav
ffmpeg -i "vordhosbn.flac"  -ac 1 -ar 44100 audio/vordhosbn.wav
ffmpeg -i "music_is_math.flac" -ac 1 -ar 44100 audio/music_is_math.wav

cd code
python3 run_analysis.py            # Figures 3, 4 (+ per-track outputs)
python3 make_fig1_fig2.py          # Figures 1, 2
python3 make_fig5_fig6.py          # Figures 5, 6
python3 fractal_zoom.py --two-level  # Figure 7
python3 box_counting.py            # Figure 8
```

Key parameters (matching the article's methods note): mono 44.1 kHz; STFT 2048/512; onset detection via positive spectral flux on a 128-band log-mel spectrogram; Hurst exponents by rescaled range (R/S) in 20 s windows with 5 s steps (windows with fewer than sixteen inter-onset intervals excluded); self-similarity over 30–90 s excerpts in 0.5 s segments with 46-dimensional feature vectors and cosine similarity; recurrence threshold at the 93rd percentile with ±2 s exclusion; box-counting over 0.5–30 s box sizes.

## Citation

If you use this code, please cite the article (full citation to be added upon publication) and this repository.

## License

MIT License (code). The article text and figures are subject to the journal's copyright terms.
