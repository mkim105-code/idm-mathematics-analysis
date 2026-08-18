"""
Multi-scale self-similarity cascade for Autechre's "Flutter".
Three nested zoom levels (60 s -> 15 s -> 3.75 s), each analyzed at a
proportionally finer segment resolution (0.5 s -> 0.125 s -> 0.03125 s),
so every panel is a 120x120 self-similarity matrix at its own scale.
Red rectangles mark the region magnified in the next panel.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import idm_dsp as d

TRACK = ("flutter", 'Autechre, "Flutter"', "audio/flutter.wav")

import sys
TWO_LEVEL = "--two-level" in sys.argv

# (start, end, seg_dur, n_fft, hop)
if TWO_LEVEL:
    LEVELS = [
        (30.0, 90.0, 0.5,      2048, 512),
        (52.0, 55.75, 0.03125,  512, 128),
    ]
    OUT = "figs/fig_multiscale_ssm_2level.png"
else:
    LEVELS = [
        (30.0, 90.0, 0.5,     2048, 512),
        (48.0, 63.0, 0.125,   1024, 256),
        (52.0, 55.75, 0.03125, 512, 128),
    ]
    OUT = "figs/fig8_multiscale_ssm.png"

def cosine_sim(F):
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-10)
    return Fn @ Fn.T

def ssm_at_scale(y, sr, t0, t1, seg_dur, n_fft, hop):
    fb = d.mel_filterbank(sr, n_fft=n_fft)
    y_exc = y[int(t0 * sr): int(t1 * sr)]
    seg_n = int(seg_dur * sr)
    feats, times = [], []
    for start in range(0, len(y_exc) - seg_n + 1, seg_n):
        seg = y_exc[start: start + seg_n]
        m = d.mfcc(seg, sr, n_mfcc=20, n_fft=n_fft, hop=hop, fb=fb)
        env = d.onset_strength(seg, sr, n_fft=n_fft, hop=hop, fb=fb)
        cen, bw = d.spectral_centroid_bandwidth(seg, sr, n_fft=n_fft, hop=hop)
        feats.append(np.concatenate([
            m.mean(axis=1), m.std(axis=1),
            [env.mean(), env.std(), cen.mean(), cen.std(), bw.mean(), bw.std()],
        ]))
        times.append(t0 + start / sr)
    F = np.array(feats)
    F = (F - F.mean(axis=0)) / (F.std(axis=0) + 1e-8)
    return cosine_sim(F), np.array(times)


y, sr = d.load_wav_mono(TRACK[2])

if TWO_LEVEL:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.6))
    labels = ["(a)  60 s / 0.5 s segments",
              "(b)  3.75 s / 0.03125 s segments"]
else:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.6))
    labels = ["(a)  60 s / 0.5 s segments",
              "(b)  15 s / 0.125 s segments",
              "(c)  3.75 s / 0.03125 s segments"]

mats = []
for (t0, t1, seg, n_fft, hop) in LEVELS:
    S, times = ssm_at_scale(y, sr, t0, t1, seg, n_fft, hop)
    mats.append((S, times, t0, t1))
    print(f"level {t0}-{t1}s seg={seg}s -> {S.shape[0]} segments")

for i, (ax, lab) in enumerate(zip(axes, labels)):
    S, times, t0, t1 = mats[i]
    n = S.shape[0]
    ax.imshow(S, origin="lower", aspect="equal", cmap="Greys",
              vmin=np.percentile(S, 5), vmax=np.percentile(S, 95),
              interpolation="nearest",
              extent=[t0, t1, t0, t1])
    ax.set_xlabel("Track time (seconds)", fontsize=10)
    if i == 0:
        ax.set_ylabel("Track time (seconds)", fontsize=10)
    ax.tick_params(labelsize=9)
    ax.set_title(lab, fontsize=11, loc="left", pad=8)
    # rectangle marking next zoom region
    if i < len(LEVELS) - 1:
        nt0, nt1 = LEVELS[i + 1][0], LEVELS[i + 1][1]
        rect = Rectangle((nt0, nt0), nt1 - nt0, nt1 - nt0,
                         fill=False, edgecolor="#c0392b", lw=2.0)
        ax.add_patch(rect)

plt.tight_layout()
fig.savefig(OUT, dpi=600, bbox_inches="tight")
plt.close(fig)
print("saved", OUT)
