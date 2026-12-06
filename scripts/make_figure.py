import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
with open("results/benchmark_summary.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows.append((r["config"], float(r["avg_per_frame_ms"]), float(r["total_inference"])))

labels = []
ms = []
for c, m, t in rows:
    name = {
        "baseline_fp32": "FP32 baseline",
        "fp16": "FP16 (ours)",
        "fp16_compile_aot": "FP16 + torch.compile",
    }.get(c, c)
    labels.append(name)
    ms.append(m)

fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
colors = ["#B4B2A9", "#1D9E75", "#D85A30"]
bars = ax.bar(labels, ms, color=colors, width=0.55)

for b, v in zip(bars, ms):
    ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.1f} ms", ha="center", va="bottom", fontsize=11)

base = ms[0]
ax.set_ylabel("Per-frame render latency (ms)")
ax.set_title("SadTalker per-frame latency on RTX 4060 Laptop (8GB), 256x256", fontsize=11)
ax.set_ylim(0, max(ms) * 1.25)
ax.text(1, ms[1] + 22, f"{base/ms[1]:.2f}x faster", ha="center", fontsize=11, color="#0F6E56", fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig("figures/latency_comparison.png", bbox_inches="tight")
print("saved figures/latency_comparison.png")
