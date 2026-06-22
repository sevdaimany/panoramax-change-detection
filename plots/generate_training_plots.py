"""Generate thesis-quality training plots from MLflow metrics (run 31050 / d14299a)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

MLFLOW_DIR = Path(__file__).parent.parent / "mlruns/870364128870792462/d14299a353584e0bae3e12fe05de0eed/metrics"
OUT_DIR = Path(__file__).parent

WARMUP_EPOCHS = 5


def load(metric: str):
    rows = (MLFLOW_DIR / metric).read_text().strip().split("\n")
    epochs, vals = [], []
    for i, row in enumerate(rows):
        _, val, _ = row.split()
        epochs.append(i)
        vals.append(float(val))
    return np.array(epochs), np.array(vals)


epochs, train_loss = load("train_loss_epoch")
_,      val_loss   = load("val_loss")
_,      val_mAP    = load("val_mAP")
_,      val_mAP50  = load("val_mAP_50")
_,      val_mAP75  = load("val_mAP_75")
_,      lr_vals    = load("lr-Adam")

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

BLUE   = "#2166ac"
ORANGE = "#d6604d"
GREEN  = "#4dac26"
PURPLE = "#7b2d8b"


# ═══════════════════════════════════════════════════════════════════════════
# Figure 1 — Loss curves (train + val)
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(epochs, train_loss, color=BLUE,   lw=2.0, label="Train loss")
ax.plot(epochs, val_loss,   color=ORANGE, lw=2.0, label="Validation loss")

# Annotate val-loss minimum
min_idx = int(np.argmin(val_loss))
ax.axvline(min_idx, color=ORANGE, lw=1.0, ls=":", alpha=0.7)
ax.scatter([min_idx], [val_loss[min_idx]], color=ORANGE, zorder=5, s=60)
ax.annotate(
    f"Min val loss\n(epoch {min_idx}, {val_loss[min_idx]:.2f})",
    xy=(min_idx, val_loss[min_idx]),
    xytext=(min_idx + 4, val_loss[min_idx] + 1.5),
    fontsize=9, color=ORANGE,
    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0),
)

# Annotate divergence region
ax.annotate(
    "Overfitting\nregion",
    xy=(35, val_loss[35]), xytext=(28, val_loss[35] + 2.0),
    fontsize=9, color="gray",
    arrowprops=dict(arrowstyle="->", color="gray", lw=0.8),
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("Training vs. Validation Loss")
ax.set_xlim(-1, 50)
ax.set_ylim(0, max(val_loss) * 1.12)
ax.legend(framealpha=0.9)

fig.tight_layout()
fig.savefig(OUT_DIR / "loss_curves.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "loss_curves.png", bbox_inches="tight")
plt.close(fig)
print("Saved loss_curves.{pdf,png}")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 2 — Validation mAP curves
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(epochs, val_mAP,   color=BLUE,   lw=2.0, label="mAP (0.50:0.05:0.95)")
ax.plot(epochs, val_mAP50, color=GREEN,  lw=2.0, label="mAP@50")
ax.plot(epochs, val_mAP75, color=PURPLE, lw=2.0, label="mAP@75")

# Annotate best mAP
best_idx = int(np.argmax(val_mAP))
ax.scatter([best_idx], [val_mAP[best_idx]], color=BLUE, zorder=5, s=60)
ax.annotate(
    f"Best mAP = {val_mAP[best_idx]:.3f}\n(epoch {best_idx})",
    xy=(best_idx, val_mAP[best_idx]),
    xytext=(best_idx - 16, val_mAP[best_idx] - 0.04),
    fontsize=9, color=BLUE,
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
)

# Annotate best mAP@50
best50_idx = int(np.argmax(val_mAP50))
ax.scatter([best50_idx], [val_mAP50[best50_idx]], color=GREEN, zorder=5, s=60)
ax.annotate(
    f"Best mAP@50 = {val_mAP50[best50_idx]:.3f}\n(epoch {best50_idx})",
    xy=(best50_idx, val_mAP50[best50_idx]),
    xytext=(best50_idx - 18, val_mAP50[best50_idx] + 0.025),
    fontsize=9, color=GREEN,
    arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0),
)

ax.set_xlabel("Epoch")
ax.set_ylabel("mAP")
ax.set_title("Validation mAP over Training")
ax.set_xlim(-1, 50)
ax.set_ylim(-0.01, max(val_mAP50) * 1.18)
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
ax.legend(framealpha=0.9)

fig.tight_layout()
fig.savefig(OUT_DIR / "map_curves.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "map_curves.png", bbox_inches="tight")
plt.close(fig)
print("Saved map_curves.{pdf,png}")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 3 — Combined 2-panel figure (for thesis)
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(13, 4.5))
gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.32)

# — Panel A: loss —
ax1 = fig.add_subplot(gs[0])
ax1.plot(epochs, train_loss, color=BLUE,   lw=2.0, label="Train loss")
ax1.plot(epochs, val_loss,   color=ORANGE, lw=2.0, label="Validation loss")

ax1.scatter([min_idx], [val_loss[min_idx]], color=ORANGE, zorder=5, s=55)
ax1.axvline(min_idx, color=ORANGE, lw=1.0, ls=":", alpha=0.6)
ax1.annotate(
    f"Min val loss\n(ep. {min_idx}, {val_loss[min_idx]:.2f})",
    xy=(min_idx, val_loss[min_idx]),
    xytext=(min_idx + 3, val_loss[min_idx] + 1.8),
    fontsize=8.5, color=ORANGE,
    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9),
)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("(a) Loss curves")
ax1.set_xlim(-1, 50)
ax1.set_ylim(0, max(val_loss) * 1.12)
ax1.legend(framealpha=0.9, fontsize=9.5)

# — Panel B: mAP —
ax2 = fig.add_subplot(gs[1])
ax2.plot(epochs, val_mAP,   color=BLUE,   lw=2.0, label="mAP")
ax2.plot(epochs, val_mAP50, color=GREEN,  lw=2.0, label="mAP@50")
ax2.plot(epochs, val_mAP75, color=PURPLE, lw=2.0, label="mAP@75")

ax2.scatter([best_idx],   [val_mAP[best_idx]],    color=BLUE,  zorder=5, s=55)
ax2.scatter([best50_idx], [val_mAP50[best50_idx]], color=GREEN, zorder=5, s=55)
ax2.annotate(
    f"Peak mAP = {val_mAP[best_idx]:.3f}\n(ep. {best_idx})",
    xy=(best_idx, val_mAP[best_idx]),
    xytext=(best_idx - 16, val_mAP[best_idx] - 0.025),
    fontsize=8.5, color=BLUE,
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
)

ax2.set_xlabel("Epoch")
ax2.set_ylabel("mAP")
ax2.set_title("(b) Validation mAP curves")
ax2.set_xlim(-1, 50)
ax2.set_ylim(-0.01, max(val_mAP50) * 1.18)
ax2.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
ax2.legend(framealpha=0.9, fontsize=9.5)

fig.suptitle("Training dynamics — panorama-adapted CYWS-3D", fontsize=12, y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "training_curves_combined.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "training_curves_combined.png", bbox_inches="tight")
plt.close(fig)
print("Saved training_curves_combined.{pdf,png}")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 4 — Loss vs mAP divergence (overlay, two y-axes)
# ═══════════════════════════════════════════════════════════════════════════
fig, ax_loss = plt.subplots(figsize=(8, 4.5))
ax_map = ax_loss.twinx()

l1, = ax_loss.plot(epochs, val_loss,  color=ORANGE, lw=2.0, label="Val loss")
l2, = ax_loss.plot(epochs, train_loss, color=BLUE,  lw=1.5, ls="--", label="Train loss")
l3, = ax_map.plot( epochs, val_mAP50, color=GREEN,  lw=2.0, label="Val mAP@50")
l4, = ax_map.plot( epochs, val_mAP,   color=PURPLE, lw=2.0, ls="-.", label="Val mAP")

# Shade overfitting region (after val-loss minimum)
ax_loss.axvspan(min_idx, 49, alpha=0.07, color=ORANGE, label="_")
ax_loss.axvline(min_idx, color=ORANGE, lw=1.0, ls=":", alpha=0.7)
ax_loss.text(min_idx + 0.5, max(val_loss) * 0.62, "overfitting region", fontsize=8.5, color=ORANGE)

ax_loss.set_xlabel("Epoch")
ax_loss.set_ylabel("Loss", color="black")
ax_map.set_ylabel("mAP", color=GREEN)
ax_map.tick_params(axis="y", colors=GREEN)
ax_map.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))

ax_loss.set_xlim(-1, 50)
ax_loss.set_title("Val loss rises while mAP continues to improve")

lines = [l1, l2, l3, l4]
labels = [l.get_label() for l in lines]
ax_loss.legend(lines, labels, framealpha=0.9, fontsize=9.5, loc="upper right")

fig.tight_layout()
fig.savefig(OUT_DIR / "loss_vs_map_divergence.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "loss_vs_map_divergence.png", bbox_inches="tight")
plt.close(fig)
print("Saved loss_vs_map_divergence.{pdf,png}")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 5 — Learning-rate schedule
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 3.5))

peak_idx = int(np.argmax(lr_vals))   # epoch 5, LR = 1e-4
peak_lr  = lr_vals[peak_idx]

ax.plot(epochs, lr_vals, color=BLUE, lw=2.0)

# Shade warmup region (epochs 0 – peak_idx-1, i.e. before the peak)
ax.axvspan(-0.5, peak_idx - 0.5, alpha=0.12, color=BLUE)
ax.axvline(peak_idx - 0.5, color=BLUE, lw=1.0, ls=":", alpha=0.7)

# Warmup label centred inside the shaded band
ax.text(
    (peak_idx - 0.5) / 2, peak_lr * 0.45,
    f"warm-up\n({peak_idx} epochs)", fontsize=9, color=BLUE,
    ha="center", va="bottom",
)

# Annotate peak LR
ax.scatter([peak_idx], [peak_lr], color=BLUE, zorder=5, s=60)
ax.annotate(
    f"Peak LR = {peak_lr:.0e}  (epoch {peak_idx})",
    xy=(peak_idx, peak_lr),
    xytext=(peak_idx + 4, peak_lr * 0.88),
    fontsize=9, color=BLUE,
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
)

# Annotate cosine decay phase
mid_cosine = (peak_idx + 49) // 2
ax.annotate(
    "cosine annealing",
    xy=(mid_cosine, lr_vals[mid_cosine]),
    xytext=(mid_cosine - 10, lr_vals[mid_cosine] + peak_lr * 0.20),
    fontsize=9, color="gray",
    arrowprops=dict(arrowstyle="->", color="gray", lw=0.9),
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Learning rate")
ax.set_title("Warm-up cosine learning-rate schedule")
ax.set_xlim(-1, 50)
ax.set_ylim(-peak_lr * 0.05, peak_lr * 1.18)
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1e"))

fig.tight_layout()
fig.savefig(OUT_DIR / "lr_schedule.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "lr_schedule.png", bbox_inches="tight")
plt.close(fig)
print("Saved lr_schedule.{pdf,png}")

print("\nAll plots saved to:", OUT_DIR.resolve())
