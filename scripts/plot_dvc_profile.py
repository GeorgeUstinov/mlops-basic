import json
from pathlib import Path

import matplotlib.pyplot as plt

plt.switch_backend("Agg")

root = Path("artifacts/docking/profiling")

baseline = json.loads((root / "baseline/profile.json").read_text())

tiny = json.loads((root / "tiny/profile.json").read_text())

fig = plt.figure(figsize=(10, 8))

metrics = [
    (
        "n_parameters",
        "Trainable parameters",
        "Parameters",
    ),
    (
        "mean_epoch_time_seconds",
        "Mean epoch time",
        "Seconds",
    ),
    (
        "molecules_per_second",
        "Training throughput",
        "Molecules / second",
    ),
    (
        "sampled_peak_rss_mib",
        "Sampled peak RSS",
        "MiB",
    ),
]

for index, (key, title, ylabel) in enumerate(metrics, start=1):
    ax = fig.add_subplot(2, 2, index)

    bars = ax.bar(
        ["Baseline", "Tiny MLP"],
        [baseline[key], tiny[key]],
        color=["#64748b", "#0d9488"],
    )

    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_ylim(0, max(baseline[key], tiny[key]) * 1.2)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(root / "comparison.png", dpi=200)
plt.close(fig)

print("Profiling comparison saved")
