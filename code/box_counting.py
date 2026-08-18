"""
Box-counting dimension of the thresholded recurrence plots (Figure 4/6 spec)
for Flutter, Vordhosbn, and Music Is Math. Produces per-track D estimates,
a log-log fit figure, and prints values for the manuscript.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import idm_dsp as d
from run_analysis import (segment_features, cosine_sim,
                          SEG, EXC_START, EXC_END, THR_PCT, MIN_GAP)

# (slug, title, path, gray level, marker, linestyle) — black-and-white safe
TRACKS = [
    ("flutter", 'Autechre, "Flutter"', "audio/flutter.wav", "0.0", "o", "-"),
    ("vordhosbn", 'Aphex Twin, "Vordhosbn"', "audio/vordhosbn.wav", "0.35", "s", "--"),
    ("music_is_math", 'Boards of Canada, "Music Is Math"', "audio/music_is_math.wav", "0.6", "^", ":"),
]


def recurrence_matrix(path):
    y, sr = d.load_wav_mono(path)
    fb = d.mel_filterbank(sr)
    y_exc = y[int(EXC_START * sr): int(EXC_END * sr)]
    F, times = segment_features(y_exc, sr, fb)
    S = cosine_sim(F)
    np.fill_diagonal(S, -1)
    gap = int(MIN_GAP / SEG)
    for i in range(S.shape[0]):
        S[i, max(0, i - gap): min(S.shape[1], i + gap + 1)] = -1
    thr = np.percentile(S[S > -1], THR_PCT)
    R = np.maximum(S >= thr, (S >= thr).T)
    return R


def box_count(R, sizes):
    N = R.shape[0]
    counts = []
    for s in sizes:
        nb = int(np.ceil(N / s))
        c = 0
        for i in range(nb):
            for j in range(nb):
                if R[i*s:(i+1)*s, j*s:(j+1)*s].any():
                    c += 1
        counts.append(c)
    return np.array(counts)


sizes = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 30, 40, 60])

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9), sharey=True)
panel_labels = ["(a)", "(b)", "(c)"]
results = {}
for ax, plab, (slug, title, path, gray, marker, ls) in zip(axes, panel_labels, TRACKS):
    R = recurrence_matrix(path)
    counts = box_count(R, sizes)
    log_inv_eps = np.log(1.0 / sizes)
    log_N = np.log(counts)
    D, b = np.polyfit(log_inv_eps, log_N, 1)
    # goodness of fit
    pred = D * log_inv_eps + b
    ss_res = np.sum((log_N - pred) ** 2)
    ss_tot = np.sum((log_N - log_N.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    results[slug] = (D, r2, int(R.sum()), counts)
    print(f"{title}: D = {D:.3f} (R^2 = {r2:.4f}), points = {int(R.sum())}")

    ax.plot(log_inv_eps, log_N, "o", ms=5.5, color="black")
    ax.plot(log_inv_eps, pred, "-", lw=1.4, color="black")
    ax.set_title(f"{plab}  {title}", fontsize=11, loc="left", pad=8,
                 fontweight="bold")
    ax.text(0.05, 0.86, f"D = {D:.2f}\n$R^2$ = {r2:.3f}",
            transform=ax.transAxes, fontsize=11,
            va="top", ha="left")
    ax.set_xlabel(r"$\log(1/\varepsilon)$", fontsize=11)
    ax.grid(True, alpha=0.25)

axes[0].set_ylabel(r"$\log N(\varepsilon)$", fontsize=11)
plt.tight_layout()
fig.savefig("figs/fig7_box_counting.png", dpi=600, bbox_inches="tight")
plt.close(fig)
print("saved figs/fig7_box_counting.png")
