
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import statistics

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "results" / "report"
CSV_FILE = REPORT / "performance_data.csv"

with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
    data = list(csv.DictReader(file))

targets = {
    "1": "Football (YOLO)",
    "2": "Orange Ball (HSV)",
    "3": "Orange Square (HSV)"
}

labels = []
average_fps = []

for target_id, target_name in targets.items():

    values = [
        float(row["fps"])
        for row in data
        if row["target"] == target_id
        and float(row["fps"]) > 0
    ]

    if values:
        avg = statistics.mean(values)
        labels.append(target_name)
        average_fps.append(avg)
        print(f"{target_name}: {avg:.2f} FPS")

if len(labels) != 3:
    raise RuntimeError(
        "FPS data is missing for one or more targets."
    )

plt.figure(figsize=(10, 6))

bars = plt.bar(labels, average_fps)

for bar, value in zip(bars, average_fps):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}",
        ha="center",
        va="bottom"
    )

plt.title("Figure 15 - FPS Comparison")
plt.ylabel("Average Processing FPS")
plt.ylim(0, max(average_fps) * 1.2)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

output = REPORT / "fig15_fps_comparison.png"
plt.savefig(output, dpi=300)

print(f"\nFigure 15 saved to: {output}")
plt.show()
