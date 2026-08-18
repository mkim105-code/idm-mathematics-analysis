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
