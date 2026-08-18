"""
Figure 5: comparative H_ioi (Vordhosbn / Music Is Math), 2 stacked panels.
Figure 6: 2x2 grid - rows = tracks, cols = (SSM, thresholded recurrence plot).
Same parameters as run_analysis.py (paper Figures 3-4 spec).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import idm_dsp as d
from run_analysis import (hurst_analysis, segment_features, cosine_sim,
                          WIN, SEG, EXC_START, EXC_END, THR_PCT, MIN_GAP, HOP, N_FFT)

TRACKS = [
    ("vordhosbn", 'Aphex Twin, "Vordhosbn"', "audio/vordhosbn.wav", "#1a2c4e"),
    ("music_is_math", 'Boards of Canada, "Music Is Math"', "audio/music_is_math.wav", "#0e7a5f"),
]

data = {}
for slug, title, path, color in TRACKS:
    y, sr = d.load_wav_mono(path)
    fb = d.mel_filterbank(sr)
    centers, h_rms, h_ioi, n_on, dur = hurst_analysis(y, sr, fb)
    y_exc = y[int(EXC_START * sr): int(EXC_END * sr)]
    F, times = segment_features(y_exc, sr, fb)
    data[slug] = dict(centers=centers, h_rms=h_rms, h_ioi=h_ioi,
                      F=F, times=times, title=title, color=color)
    print(slug, "H_rms mean %.3f | H_ioi mean %.3f" %
          (np.nanmean(h_rms), np.nanmean(h_ioi)))

# ----------------------------------------------------------------- Figure 5
fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.2), sharex=False)
for ax, (slug, title, path, color) in zip(axes, TRACKS):
    dd = data[slug]
    ax.plot(dd["centers"], dd["h_ioi"], marker="o", ms=3.5, lw=1.4,
            color=color, label=r"Hurst Exponent ($H_{ioi}$)")
    ax.axhline(0.5, color="#c0392b", ls="--", lw=1.2,
               label="Random Walk Threshold (H = 0.5)")
    ax.axhspan(0.05, 0.5, color="red", alpha=0.06)
    ax.set_ylim(0.05, 1.45)
    ax.set_xlim(0, max(dd["centers"]) + 12)
    ax.set_ylabel(r"Hurst Exponent ($H_{ioi}$)", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=color, loc="left")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.25)
axes[1].set_xlabel("Track Timeline (Seconds)", fontsize=11, fontweight="bold")
plt.tight_layout()
fig.savefig("figs/fig5_hioi_comparison.png", dpi=600, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------- Figure 6
import sys
SHOW_TITLES = "--no-titles" not in sys.argv
OUT6 = "figs/fig6_ssm_recurrence_grid.png" if SHOW_TITLES else "figs/fig6_ssm_recurrence_grid_no_titles.png"
fig = plt.figure(figsize=(14.2, 12.2), constrained_layout=True)
gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1])
panel_labels = [["(a)", "(b)"], ["(c)", "(d)"]]
ticks = np.arange(int(np.ceil(EXC_START / 10) * 10), EXC_END + 1, 10)

for r, (slug, title, path, color) in enumerate(TRACKS):
    dd = data[slug]
    S = cosine_sim(dd["F"])
    times = dd["times"]

    # --- SSM (left column)
    ax = fig.add_subplot(gs[r, 0])
    im = ax.imshow(S, origin="lower", aspect="equal", cmap="Greys",
                   vmin=np.percentile(S, 5), vmax=np.percentile(S, 95),
                   interpolation="nearest")
    pos = [int(np.argmin(np.abs(times - t))) for t in ticks]
    ax.set_xticks(pos); ax.set_xticklabels([str(t) for t in ticks], fontsize=10)
    ax.set_yticks(pos); ax.set_yticklabels([str(t) for t in ticks], fontsize=10)
    ax.set_xlabel("Track time (seconds)", fontsize=11)
    ax.set_ylabel("Track time (seconds)", fontsize=11)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine similarity", fontsize=10)
    cbar.ax.tick_params(labelsize=8)
    if SHOW_TITLES:
        ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left", pad=10)
    ax.text(-0.13, 1.03, panel_labels[r][0], transform=ax.transAxes,
            fontsize=17, fontweight="bold", va="bottom", ha="left")

    # --- recurrence (right column)
    S2 = S.copy()
    np.fill_diagonal(S2, -1)
    gap = int(MIN_GAP / SEG)
    for i in range(S2.shape[0]):
        S2[i, max(0, i - gap): min(S2.shape[1], i + gap + 1)] = -1
    thr = np.percentile(S2[S2 > -1], THR_PCT)
    R = np.maximum(S2 >= thr, (S2 >= thr).T)
    yi, xi = np.where(R)

    ax = fig.add_subplot(gs[r, 1])
    ax.scatter(times[xi], times[yi], s=5, c="black", marker="s", linewidths=0)
    ax.set_xlim(EXC_START, EXC_END); ax.set_ylim(EXC_START, EXC_END)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.tick_params(labelsize=10)
    ax.set_xlabel("Track time (seconds)", fontsize=11)
    ax.set_ylabel("Track time (seconds)", fontsize=11)
    ax.grid(False)
    ax.text(-0.13, 1.03, panel_labels[r][1], transform=ax.transAxes,
            fontsize=17, fontweight="bold", va="bottom", ha="left")

fig.savefig(OUT6, dpi=600, bbox_inches="tight")
plt.close(fig)
print("saved figs/fig5_hioi_comparison.png,", OUT6)
