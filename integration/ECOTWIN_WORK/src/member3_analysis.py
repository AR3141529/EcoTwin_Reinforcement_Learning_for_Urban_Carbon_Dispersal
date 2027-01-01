from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "rl"

df = pd.read_csv(
    OUTPUT / "member3_evaluation.csv",
    index_col=0
)

baseline = df.loc["Fixed-time"]
ppo = df.loc["PPO"]

metrics = {
    "CO2 Reduction": "co2_kg",
    "Waiting Time Reduction": "wait_s_per_junction_visit",
    "Queue Reduction": "mean_queue"
}

results = []

for name, column in metrics.items():
    reduction = (
        (baseline[column] - ppo[column])
        / baseline[column]
    ) * 100

    results.append({
        "Metric": name,
        "Baseline": baseline[column],
        "PPO": ppo[column],
        "Reduction (%)": round(reduction, 2)
    })

summary = pd.DataFrame(results)

print("\nPerformance Improvement:")
print(summary.to_string(index=False))

summary.to_csv(
    OUTPUT / "member3_performance_summary.csv",
    index=False
)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

charts = [
    ("co2_kg", "CO2 Emissions (kg)"),
    ("wait_s_per_junction_visit", "Waiting Time (seconds)"),
    ("mean_queue", "Average Queue Length")
]

for ax, (column, title) in zip(axes, charts):
    bars = ax.bar(
        df.index,
        df[column],
        color=["#94a3b8", "#f59e0b", "#16a34a"]
    )

    ax.set_title(title)
    ax.bar_label(bars, fmt="%.2f")
    ax.margins(y=0.15)
    ax.tick_params(axis="x", rotation=15)

fig.suptitle("EcoTwin: Controller Performance Comparison")
plt.tight_layout()

plt.savefig(
    OUTPUT / "member3_comparison.png",
    dpi=300
)

plt.close(fig)

print("\nPerformance summary saved successfully.")
print("Comparison graph saved successfully.")
