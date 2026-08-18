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
