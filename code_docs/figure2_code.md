# Figure 2 — Spectrogram Excerpt, Boards of Canada 'Music Is Math' (60–65 s)

- Output: `figs/fig2_mim_spectrogram.png`
- Run: `python3 make_fig1_fig2.py`
- Requirements: Python 3.10+, numpy, matplotlib; ffmpeg; audio files in `audio/` (mono 44.1 kHz WAV)
- Audio sources: Autechre, 'Flutter' (*Anti EP*, 1994; *EPs 1991–2002* remaster); Aphex Twin, 'Vordhosbn' (*Drukqs*, 2001); Boards of Canada, 'Music Is Math' (*Geogaddi*, 2002) — lossless

## idm_dsp.py (shared library)

```python
"""
Pure-numpy port of the librosa functions used in the original Colab pipeline
(MFCC, onset strength, onset detection, spectral centroid/bandwidth, RMS)
plus R/S Hurst exponent estimation.

Matches librosa defaults as closely as possible:
- STFT: n_fft=2048, hop=512, hann window, centered (reflect padding)
- Mel: 128 bands, Slaney filterbank, power spectrogram
- MFCC: DCT-II (ortho) of power_to_db(melspectrogram), first n_mfcc coeffs
- onset_strength: mean over mel bands of positive first difference of dB mel spec
"""
import wave
import numpy as np


# ---------------------------------------------------------------- audio I/O
def load_wav_mono(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        sw = w.getsampwidth()
        ch = w.getnchannels()
        raw = w.readframes(n)
    if sw == 2:
        y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        y = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    if ch > 1:
        y = y.reshape(-1, ch).mean(axis=1)
    return y, sr


# ---------------------------------------------------------------- STFT
def stft_power(y, n_fft=2048, hop=512, center=True, chunk=4096):
    """Power spectrogram |STFT|^2, shape (1 + n_fft//2, n_frames).
    Processed in frame chunks to bound memory on long tracks."""
    if center:
        y = np.pad(y, n_fft // 2, mode="reflect")
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    n_frames = 1 + (len(y) - n_fft) // hop
    out = np.empty((1 + n_fft // 2, n_frames), dtype=np.float32)
    for c0 in range(0, n_frames, chunk):
        c1 = min(c0 + chunk, n_frames)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(c0, c1)[:, None]
        frames = y[idx] * win[None, :]
        spec = np.fft.rfft(frames, n=n_fft, axis=1)
        out[:, c0:c1] = (np.abs(spec) ** 2).T.astype(np.float32)
    return out


# ---------------------------------------------------------------- mel / MFCC
def hz_to_mel(f):
    """Slaney mel scale."""
    f = np.asanyarray(f, dtype=np.float64)
    mel = f / (200.0 / 3)
    log_step = np.log(6.4) / 27.0
    brk = 1000.0
    brk_mel = brk / (200.0 / 3)
    return np.where(f >= brk, brk_mel + np.log(np.maximum(f, brk) / brk) / log_step, mel)


def mel_to_hz(m):
    m = np.asanyarray(m, dtype=np.float64)
    log_step = np.log(6.4) / 27.0
    brk_mel = 15.0
    f = m * (200.0 / 3)
    return np.where(m >= brk_mel, 1000.0 * np.exp(log_step * (m - brk_mel)), f)


def mel_filterbank(sr, n_fft=2048, n_mels=128, fmin=0.0, fmax=None):
    if fmax is None:
        fmax = sr / 2.0
    fft_freqs = np.linspace(0, sr / 2.0, 1 + n_fft // 2)
    mel_pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(fft_freqs)))
    fdiff = np.diff(mel_pts)
    ramps = mel_pts[:, None] - fft_freqs[None, :]
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        fb[i] = np.maximum(0, np.minimum(lower, upper))
    # Slaney normalization
    enorm = 2.0 / (mel_pts[2 : n_mels + 2] - mel_pts[:n_mels])
    fb *= enorm[:, None]
    return fb.astype(np.float32)


def power_to_db(S, amin=1e-10, top_db=80.0):
    log_spec = 10.0 * np.log10(np.maximum(amin, S))
    if top_db is not None:
        log_spec = np.maximum(log_spec, log_spec.max() - top_db)
    return log_spec


_DCT_CACHE = {}


def dct_matrix(n_out, n_in):
    key = (n_out, n_in)
    if key not in _DCT_CACHE:
        n = np.arange(n_in)
        k = np.arange(n_out)[:, None]
        M = np.cos(np.pi * k * (2 * n[None, :] + 1) / (2 * n_in))
        M *= np.sqrt(2.0 / n_in)
        M[0] *= 1.0 / np.sqrt(2.0)
        _DCT_CACHE[key] = M
    return _DCT_CACHE[key]


def melspectrogram(y, sr, n_fft=2048, hop=512, n_mels=128, fb=None):
    S = stft_power(y, n_fft=n_fft, hop=hop)
    if fb is None:
        fb = mel_filterbank(sr, n_fft=n_fft, n_mels=n_mels)
    return fb @ S


def mfcc(y, sr, n_mfcc=20, n_fft=2048, hop=512, fb=None):
    M = power_to_db(melspectrogram(y, sr, n_fft=n_fft, hop=hop, fb=fb))
    return dct_matrix(n_mfcc, M.shape[0]) @ M


def onset_strength(y, sr, n_fft=2048, hop=512, fb=None, lag=1):
    """Spectral-flux onset envelope on dB mel spectrogram (librosa-style)."""
    M = power_to_db(melspectrogram(y, sr, n_fft=n_fft, hop=hop, fb=fb))
    diff = M[:, lag:] - M[:, :-lag]
    env = np.mean(np.maximum(0.0, diff), axis=0)
    # pad to align with frame times (librosa pads at the start)
    return np.concatenate([np.zeros(lag), env])


def spectral_centroid_bandwidth(y, sr, n_fft=2048, hop=512):
    S = np.sqrt(stft_power(y, n_fft=n_fft, hop=hop))
    freqs = np.linspace(0, sr / 2.0, S.shape[0])
    norm = S.sum(axis=0) + 1e-10
    centroid = (freqs[:, None] * S).sum(axis=0) / norm
    bandwidth = np.sqrt(((np.abs(freqs[:, None] - centroid[None, :]) ** 2) * S).sum(axis=0) / norm)
    return centroid, bandwidth


def rms_series(y, frame=2048, hop=512, center=True, chunk=8192):
    if center:
        y = np.pad(y, frame // 2, mode="reflect")
    n_frames = 1 + (len(y) - frame) // hop
    out = np.empty(n_frames, dtype=np.float64)
    for c0 in range(0, n_frames, chunk):
        c1 = min(c0 + chunk, n_frames)
        idx = np.arange(frame)[None, :] + hop * np.arange(c0, c1)[:, None]
        out[c0:c1] = np.sqrt(np.mean(y[idx] ** 2, axis=1))
    return out


# ---------------------------------------------------------------- onsets
def onset_detect(env, sr, hop=512):
    """Peak-picking on a normalized onset envelope, following librosa's
    default peak_pick parameters (converted to frames at this sr/hop)."""
    env = env / (env.max() + 1e-10)
    spf = sr / hop  # frames per second ~86
    pre_max = int(np.ceil(0.03 * spf))
    post_max = int(np.ceil(0.00 * spf)) + 1
    pre_avg = int(np.ceil(0.10 * spf))
    post_avg = int(np.ceil(0.10 * spf)) + 1
    wait = int(np.ceil(0.03 * spf))
    delta = 0.07
    peaks = []
    last = -np.inf
    for i in range(len(env)):
        i0m, i1m = max(0, i - pre_max), min(len(env), i + post_max)
        if env[i] != env[i0m:i1m].max():
            continue
        i0a, i1a = max(0, i - pre_avg), min(len(env), i + post_avg)
        if env[i] < env[i0a:i1a].mean() + delta:
            continue
        if i - last < wait:
            continue
        peaks.append(i)
        last = i
    return np.array(peaks)


# ---------------------------------------------------------------- Hurst (R/S)
def hurst_rs(x, min_chunk=8):
    """Rescaled-range (R/S) Hurst exponent estimate.

    Splits the series into non-overlapping chunks over a log-spaced range of
    sizes, averages R/S per size, and fits the log-log slope.
    Returns np.nan when the series is too short or degenerate.
    """
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    if N < 2 * min_chunk or np.std(x) < 1e-12:
        return np.nan
    max_chunk = N // 2
    sizes = np.unique(np.floor(np.exp(np.linspace(np.log(min_chunk), np.log(max_chunk), 12))).astype(int))
    log_n, log_rs = [], []
    for n in sizes:
        if n < min_chunk:
            continue
        n_chunks = N // n
        rs_vals = []
        for c in range(n_chunks):
            seg = x[c * n : (c + 1) * n]
            z = seg - seg.mean()
            cum = np.cumsum(z)
            R = cum.max() - cum.min()
            S = seg.std(ddof=1)
            if S > 1e-12 and R > 0:
                rs_vals.append(R / S)
        if rs_vals:
            log_n.append(np.log(n))
            log_rs.append(np.log(np.mean(rs_vals)))
    if len(log_n) < 4:
        return np.nan
    slope, _ = np.polyfit(log_n, log_rs, 1)
    return float(slope)
```

## make_fig1_fig2.py

```python
"""
Figure 1: waveform excerpt, Aphex Twin "Vordhosbn" (7-16 s).
Figure 2: spectrogram excerpt, Boards of Canada "Music Is Math" (album version),
loop passage. Styled to match Figures 3-8 (same fonts, clean frames, B/W-safe).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import idm_dsp as d

# ---------------------------------------------------------------- Figure 1
y, sr = d.load_wav_mono("audio/vordhosbn.wav")
t0, t1 = 7.0, 16.0
seg = y[int(t0 * sr): int(t1 * sr)]
seg = seg / (np.abs(seg).max() + 1e-9)

n_bins = 3600
L = len(seg) // n_bins * n_bins
x = seg[:L].reshape(n_bins, -1)
lo, hi = x.min(axis=1), x.max(axis=1)
t = np.linspace(t0, t1, n_bins)

fig, ax = plt.subplots(figsize=(9.5, 3.4))
ax.fill_between(t, lo, hi, color="#1a2c4e", lw=0)
ax.set_xlim(t0, t1)
ax.set_ylim(-1.05, 1.05)
ax.set_xlabel("Track time (seconds)", fontsize=11)
ax.set_ylabel("Amplitude", fontsize=11)
ax.tick_params(labelsize=10)
ax.grid(True, alpha=0.2)
for spine in ax.spines.values():
    spine.set_linewidth(1.0)
plt.tight_layout()
fig.savefig("figs/fig1_vordhosbn_waveform.png", dpi=600, bbox_inches="tight")
plt.close(fig)
print("saved figs/fig1_vordhosbn_waveform.png")

# ---------------------------------------------------------------- Figure 2
y, sr = d.load_wav_mono("audio/music_is_math.wav")
t0, t1 = 60.0, 65.0
seg = y[int(t0 * sr): int(t1 * sr)]

S = d.stft_power(seg, n_fft=2048, hop=512)
S_db = d.power_to_db(S, top_db=80.0)
freqs = np.linspace(0, sr / 2.0, S.shape[0])
times = t0 + np.arange(S.shape[1]) * 512 / sr

fig, ax = plt.subplots(figsize=(9.5, 3.8))
fmin = 32.0
mask = freqs >= fmin
im = ax.pcolormesh(times, freqs[mask], S_db[mask], cmap="Greys",
                   vmin=S_db.max() - 80, vmax=S_db.max(),
                   shading="auto", rasterized=True)
ax.set_yscale("log")
ax.set_ylim(fmin, sr / 2.0)
yticks = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
ax.set_yticks(yticks)
ax.set_yticklabels([str(v) for v in yticks], fontsize=9)
ax.set_xlabel("Track time (seconds)", fontsize=11)
ax.set_ylabel("Frequency (Hz)", fontsize=11)
ax.tick_params(labelsize=10)
for spine in ax.spines.values():
    spine.set_linewidth(1.0)
cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Power (dB)", fontsize=10)
cbar.ax.tick_params(labelsize=8)
plt.tight_layout()
fig.savefig("figs/fig2_mim_spectrogram.png", dpi=600, bbox_inches="tight")
plt.close(fig)
print("saved figs/fig2_mim_spectrogram.png")
```
