import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================================
# Style
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix",

    "font.size": 8,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,

    "lines.linewidth": 1.6,
    "lines.markersize": 5,
})

xticks = [0, 2, 4, 6, 8, 10]

# 颜色：4 / 8
COLOR_4 = "#1f77b4"   # blue
COLOR_8 = "#d62728"   # red

# 线型：方法
LINE_TREE = "--"      # Trees
LINE_TABLE = "-"      # Tables

# ============================================================
# 1. Load CSVs
# ============================================================

dataset = "codesearchnet"
k=10
# ---------------- RPT ----------------
df_rpt = pd.read_csv(f"{dataset}_RPT_l2.csv")
df_rpt = df_rpt[
    (df_rpt["TopK"] == k) &
    (df_rpt["LeafSize"] == 25)
    ].copy()

# 如果 RPT 的 Method 列里包含 4 / 8
df_rpt4 = df_rpt[df_rpt["Method"].astype(str).str.contains("4", regex=False)].copy()
df_rpt8 = df_rpt[df_rpt["Method"].astype(str).str.contains("8", regex=False)].copy()

# ---------------- Join ----------------
df_join = pd.read_csv(f"{dataset}_l2_100.csv")
df_join = df_join[
    (df_join["TopK"] == k) &
    (df_join["top_m"] == 25) &
    (df_join["iProbe"] == 3)
    ].copy()

# Method 形如 "4 approx_join", "8 approx_join"
df_join4 = df_join[df_join["Method"].astype(str).str.startswith("4")].copy()
df_join8 = df_join[df_join["Method"].astype(str).str.startswith("8")].copy()

# 排序，避免折线乱连
for df in [df_rpt4, df_rpt8, df_join4, df_join8]:
    df.sort_values("NNDescent Iterations", inplace=True)

# ============================================================
# 2. Plot: Accuracy | Distance
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharex=True)

# ---------------- Accuracy ----------------
ax = axes[0]

if not df_rpt4.empty:
    ax.plot(
        df_rpt4["NNDescent Iterations"],
        df_rpt4["NNDescent Accuracy"],
        linestyle=LINE_TREE,
        color=COLOR_4,
        marker="o",
        label="Trees=4"
    )

if not df_rpt8.empty:
    ax.plot(
        df_rpt8["NNDescent Iterations"],
        df_rpt8["NNDescent Accuracy"],
        linestyle=LINE_TREE,
        color=COLOR_8,
        marker="o",
        label="Trees=8"
    )

if not df_join4.empty:
    ax.plot(
        df_join4["NNDescent Iterations"],
        df_join4["NNDescent Accuracy"],
        linestyle=LINE_TABLE,
        color=COLOR_4,
        marker="o",
        label="Tables=4"
    )

if not df_join8.empty:
    ax.plot(
        df_join8["NNDescent Iterations"],
        df_join8["NNDescent Accuracy"],
        linestyle=LINE_TABLE,
        color=COLOR_8,
        marker="o",
        label="Tables=8"
    )

ax.set_title("Accuracy")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel(f"Recall@{k}")
ax.set_xticks(xticks)
ax.grid(True, linestyle=":", alpha=0.6)

# ---------------- Distance ----------------
ax = axes[1]

if not df_rpt4.empty:
    ax.plot(
        df_rpt4["NNDescent Iterations"],
        df_rpt4["Construction distance cost"].astype(float)
        + df_rpt4["Distance computation"].astype(float),
        linestyle=LINE_TREE,
        color=COLOR_4,
        marker="o",
        label="Trees=4"
    )

if not df_rpt8.empty:
    ax.plot(
        df_rpt8["NNDescent Iterations"],
        df_rpt8["Construction distance cost"].astype(float)
        + df_rpt8["Distance computation"].astype(float),
        linestyle=LINE_TREE,
        color=COLOR_8,
        marker="o",
        label="Trees=8"
    )

if not df_join4.empty:
    ax.plot(
        df_join4["NNDescent Iterations"],
        df_join4["Construction distance cost per point"].astype(float)
        + df_join4["Distance computation"].astype(float),
        linestyle=LINE_TABLE,
        color=COLOR_4,
        marker="o",
        label="Tables=4"
    )

if not df_join8.empty:
    ax.plot(
        df_join8["NNDescent Iterations"],
        df_join8["Construction distance cost per point"].astype(float)
        + df_join8["Distance computation"].astype(float),
        linestyle=LINE_TABLE,
        color=COLOR_8,
        marker="o",
        label="Tables=8"
    )

ax.set_title("Distance Cost")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel("Avg #dist/point")
ax.set_xticks(xticks)
ax.grid(True, linestyle=":", alpha=0.6)

# ============================================================
# 3. Legend
# ============================================================

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=False,
    bbox_to_anchor=(0.5, 1.14),
    columnspacing=1.1,
    handletextpad=0.4
)

# ============================================================
# 4. Layout + Save
# ============================================================

plt.tight_layout(pad=0.6)
plt.subplots_adjust(top=0.84, left=0.10, right=0.98)

plt.savefig(
    f"{dataset}_k={k}_.png",
    bbox_inches="tight"
)

plt.show()