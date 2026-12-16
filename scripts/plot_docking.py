import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

plt.switch_backend("Agg")

artifacts = Path("artifacts/docking")

history = json.loads((artifacts / "history.json").read_text())

metrics = json.loads((artifacts / "metrics.json").read_text())

with (artifacts / "test_predictions.csv").open() as file:
    rows = list(csv.DictReader(file))

actual = [float(row["actual_score"]) for row in rows]
predicted = [float(row["predicted_score"]) for row in rows]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Learning curves
ax1.plot(
    [row["epoch"] for row in history],
    [row["train_loss"] for row in history],
    label="Train",
)

ax1.plot(
    [row["epoch"] for row in history],
    [row["validation_loss"] for row in history],
    label="Validation",
)

ax1.axvline(
    metrics["best_epoch"],
    color="grey",
    linestyle="--",
    label="Best epoch",
)

ax1.set_xlabel("Epoch")
ax1.set_ylabel("MSE")
ax1.set_title("Learning curves")
ax1.legend()
ax1.grid(alpha=0.2)

# Predicted vs actual
ax2.scatter(
    actual,
    predicted,
    alpha=0.35,
    s=14,
)

lower = min(actual + predicted)
upper = max(actual + predicted)

ax2.plot(
    [lower, upper],
    [lower, upper],
    linestyle="--",
    color="grey",
)

ax2.set_xlim(lower, upper)
ax2.set_ylim(lower, upper)
ax2.set_aspect("equal", adjustable="box")
ax2.set_xlabel("Actual docking score")
ax2.set_ylabel("Predicted docking score")
ax2.set_title(f"Test predictions (R² = {metrics['test']['r2']:.3f})")
ax2.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(artifacts / "training_results.png", dpi=200)

plt.close(fig)

print("Plot saved to artifacts/docking/training_results.png")
