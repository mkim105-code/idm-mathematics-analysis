# Figure 4 — Self-Similarity Matrix and Recurrence Plot of 'Flutter' (30–90 s)

- Output: `figs/flutter_ssm_recurrence_ab.png`
- Run: `python3 run_analysis.py`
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

## run_analysis.py

```python
"""
Hurst (H_rms + H_ioi) and self-similarity/recurrence analysis for
Aphex Twin "Vordhosbn" and Boards of Canada "Music Is Math",
replicating the parameters of the paper's Figures 3 and 4.

Figure 3 spec : sliding window 20 s, step 5 s; H_rms from RMS energy,
                H_ioi from drum-attack inter-onset intervals; R/S estimator.
Figure 4 spec : 30-90 s excerpt, 0.5 s segments, features = MFCC(20) mean+std
                + onset strength mean+std + spectral centroid mean+std
                + spectral bandwidth mean+std, standardized, cosine similarity;
                recurrence = 93rd percentile threshold, +-2 s neighbors excluded.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import idm_dsp as d

TRACKS = [
    ("vordhosbn", 'Aphex Twin, "Vordhosbn"', "audio/vordhosbn.wav"),
    ("music_is_math", 'Boards of Canada, "Music Is Math"', "audio/music_is_math.wav"),
    ("flutter", 'Autechre, "Flutter"', "audio/flutter.wav"),
]

WIN, STEP = 20.0, 5.0          # Hurst sliding window (s)
SEG = 0.5                      # SSM segment (s)
EXC_START, EXC_END = 30, 90    # excerpt for SSM/recurrence (s)
THR_PCT = 93                   # recurrence threshold percentile
MIN_GAP = 2.0                  # excluded near-diagonal band (s)
N_FFT, HOP = 2048, 512


def hurst_analysis(y, sr, fb):
    hop_t = HOP / sr
    rms = d.rms_series(y, frame=N_FFT, hop=HOP)
    env = d.onset_strength(y, sr, fb=fb)
    onset_frames = d.onset_detect(env, sr, hop=HOP)
    onset_times = onset_frames * hop_t
    dur = len(y) / sr

    centers, h_rms, h_ioi = [], [], []
    t = 0.0
    while t + WIN <= dur:
        t0, t1 = t, t + WIN
        centers.append(t0 + WIN / 2)
        # H_rms
        f0, f1 = int(t0 / hop_t), int(t1 / hop_t)
        h_rms.append(d.hurst_rs(rms[f0:f1]))
        # H_ioi
        ons = onset_times[(onset_times >= t0) & (onset_times < t1)]
        ioi = np.diff(ons)
        h_ioi.append(d.hurst_rs(ioi) if len(ioi) >= 16 else np.nan)
        t += STEP
    return np.array(centers), np.array(h_rms), np.array(h_ioi), len(onset_times), dur


def plot_hurst(slug, title, centers, h_rms, h_ioi):
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 8.5), sharex=True)
    panels = [
        (h_rms, "Macro Level: RMS Energy",
         r"Hurst Exponent ($H_{rms}$)", "#1a2c4e", "o"),
        (h_ioi, "Micro Level: Inter-Onset Intervals",
         r"Hurst Exponent ($H_{ioi}$)", "#0e7a5f", "o"),
    ]
    for ax, (h, ptitle, ylab, color, mk) in zip(axes, panels):
        ax.plot(centers, h, marker=mk, ms=3.5, lw=1.4, color=color,
                label=ylab.replace("Exponent ", "Exponent "))
        ax.axhline(0.5, color="#c0392b", ls="--", lw=1.2, label="Random Walk Threshold (H = 0.5)")
        ax.axhspan(0.05, 0.5, color="red", alpha=0.06)
        ax.set_ylim(0.05, 1.45)
        ax.set_ylabel(ylab, fontsize=11, fontweight="bold")
        ax.set_title(ptitle, fontsize=10, fontweight="bold", color=color, loc="left")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.grid(True, alpha=0.25)
    axes[1].set_xlabel("Track Timeline (Seconds)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"figs/{slug}_hurst.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def segment_features(y_exc, sr, fb):
    seg_n = int(SEG * sr)
    feats, times = [], []
    for start in range(0, len(y_exc) - seg_n + 1, seg_n):
        seg = y_exc[start : start + seg_n]
        m = d.mfcc(seg, sr, n_mfcc=20, fb=fb)
        env = d.onset_strength(seg, sr, fb=fb)
        cen, bw = d.spectral_centroid_bandwidth(seg, sr)
        feats.append(np.concatenate([
            m.mean(axis=1), m.std(axis=1),
            [env.mean(), env.std(), cen.mean(), cen.std(), bw.mean(), bw.std()],
        ]))
        times.append(EXC_START + start / sr)
    F = np.array(feats)
    F = (F - F.mean(axis=0)) / (F.std(axis=0) + 1e-8)  # StandardScaler
    return F, np.array(times)


def cosine_sim(F):
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-10)
    return Fn @ Fn.T


def plot_ssm_recurrence(slug, F, times):
    S = cosine_sim(F)

    # ---- (a) SSM
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(S, origin="lower", aspect="equal", cmap="Greys",
                   vmin=np.percentile(S, 5), vmax=np.percentile(S, 95),
                   interpolation="nearest")
    ticks = np.arange(int(np.ceil(EXC_START / 10) * 10), EXC_END + 1, 10)
    pos = [int(np.argmin(np.abs(times - t))) for t in ticks]
    ax.set_xticks(pos); ax.set_xticklabels([str(t) for t in ticks], fontsize=10)
    ax.set_yticks(pos); ax.set_yticklabels([str(t) for t in ticks], fontsize=10)
    ax.set_xlabel("Track time (seconds)", fontsize=12)
    ax.set_ylabel("Track time (seconds)", fontsize=12)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine similarity", fontsize=11)
    cbar.ax.tick_params(labelsize=9)
    plt.tight_layout()
    fig.savefig(f"figs/{slug}_ssm.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # ---- (b) recurrence
    S2 = S.copy()
    np.fill_diagonal(S2, -1)
    gap = int(MIN_GAP / SEG)
    for i in range(S2.shape[0]):
        S2[i, max(0, i - gap) : min(S2.shape[1], i + gap + 1)] = -1
    thr = np.percentile(S2[S2 > -1], THR_PCT)
    R = np.maximum(S2 >= thr, (S2 >= thr).T)
    yi, xi = np.where(R)

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.scatter(times[xi], times[yi], s=5, c="black", marker="s", linewidths=0)
    ax.set_xlim(EXC_START, EXC_END); ax.set_ylim(EXC_START, EXC_END)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.tick_params(labelsize=10)
    ax.set_xlabel("Track time (seconds)", fontsize=12)
    ax.set_ylabel("Track time (seconds)", fontsize=12)
    ax.grid(False)
    plt.tight_layout()
    fig.savefig(f"figs/{slug}_recurrence.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return int(R.sum()), float(thr)


def combine_ab(slug):
    import matplotlib.image as mpimg
    a = mpimg.imread(f"figs/{slug}_ssm.png")
    b = mpimg.imread(f"figs/{slug}_recurrence.png")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    for ax, img, lab in zip(axes, [a, b], ["(a)", "(b)"]):
        ax.imshow(img); ax.axis("off")
        ax.text(0.0, 1.04, lab, transform=ax.transAxes, fontsize=18,
                fontweight="bold", va="bottom", ha="left")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.06)
    fig.savefig(f"figs/{slug}_ssm_recurrence_ab.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for slug, title, path in TRACKS:
        y, sr = d.load_wav_mono(path)
        fb = d.mel_filterbank(sr)
        print(f"\n=== {title} | sr={sr}, dur={len(y)/sr:.1f}s ===")

        centers, h_rms, h_ioi, n_onsets, dur = hurst_analysis(y, sr, fb)
        plot_hurst(slug, title, centers, h_rms, h_ioi)
        v = h_ioi[~np.isnan(h_ioi)]
        print(f"onsets detected: {n_onsets} ({n_onsets/dur:.2f}/s)")
        print(f"H_rms  mean={np.nanmean(h_rms):.3f}  range=({np.nanmin(h_rms):.3f},{np.nanmax(h_rms):.3f})")
        print(f"H_ioi  mean={v.mean():.3f}  range=({v.min():.3f},{v.max():.3f})  "
              f"windows<0.5: {(v<0.5).sum()}/{len(v)}  NaN windows: {np.isnan(h_ioi).sum()}")

        y_exc = y[int(EXC_START * sr) : int(EXC_END * sr)]
        F, times = segment_features(y_exc, sr, fb)
        npts, thr = plot_ssm_recurrence(slug, F, times)
        combine_ab(slug)
        print(f"segments: {len(times)}, recurrence threshold={thr:.3f}, points={npts}")
    print("\nDone.")
```
