
import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "results" / "report"

CSV_FILE = REPORT / "performance_data.csv"

with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
    data = list(csv.DictReader(file))

# Select orange square with tracking enabled
tracking_data = [
    row for row in data
    if row["target"] == "3"
    and row["tracking"] == "1"
]

if not tracking_data:
    raise RuntimeError("No active tracking data found.")

time_values = [
    float(row["time"]) for row in tracking_data
]

pan_values = [
    float(row["pan"]) for row in tracking_data
]

tilt_values = [
    float(row["tilt"]) for row in tracking_data
]

# Start time from zero
start_time = time_values[0]
time_values = [
    t - start_time for t in time_values
]

plt.figure(figsize=(12, 6))

plt.plot(
    time_values,
    pan_values,
    label="Pan Command",
    linewidth=1.8,
    color="royalblue"
)

plt.plot(
    time_values,
    tilt_values,
    label="Tilt Command",
    linewidth=1.8,
    color="darkorange"
)

# Configured command limits
plt.axhline(
    y=0.4,
    color="red",
    linestyle="--",
    alpha=0.5,
    label="Command Limits"
)

plt.axhline(
    y=-0.4,
    color="red",
    linestyle="--",
    alpha=0.5
)

plt.title(
    "Figure 16 - Simulated Pan-Tilt Response"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Commanded Position")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

OUTPUT = REPORT / "fig16_pan_tilt_response.png"

plt.savefig(OUTPUT, dpi=300)

print("Figure 16 generated successfully!")
print("Saved to:", OUTPUT)

plt.show()
