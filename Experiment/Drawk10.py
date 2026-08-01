import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================================
# Style（保持你之前论文风格）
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

# 颜色定义（明确写死，避免以后混乱）
COLOR_RANDOM = "black"
COLOR_K10 = "#1f77b4"   # blue
COLOR_K20 = "#d62728"   # red

# ============================================================
# 1. Load CSVs
# ============================================================

# Random (k=10 only)
df_rand = pd.read_csv("landmark result/random_init/random_init_seed46.csv")
df_rand = df_rand[df_rand["TopK"] == 10].copy()

# RPT k=10 (4 Trees)
df_rpt10 = pd.read_csv("landmark result/RPT_centering/RPT_centering_seed72_10NN.csv")
df_rpt10 = df_rpt10[
    (df_rpt10["TopK"] == 10) &
    (df_rpt10["LeafSize"] == 25) &
    (df_rpt10["Method"].str.contains("4"))
    ].copy()

# Join k=10 (4 Tables)
df_join10 = pd.read_csv("landmark_result/approx_join_centering/approx_join_seed72_10NN.csv")
df_join10 = df_join10[
    (df_join10["TopK"] == 10) &
    (df_join10["top_m"] == 25) &
    (df_join10["iProbe"] == 3) &
    (df_join10["Method"].str.contains("4"))
    ].copy()

# RPT k=20 (4 Trees)
df_rpt20 = pd.read_csv("landmark result/RPT_centering/RPT_centering_seed82.csv")
df_rpt20 = df_rpt20[
    (df_rpt20["TopK"] == 20) &
    (df_rpt20["LeafSize"] == 25) &
    (df_rpt20["Method"].str.contains("4"))
    ].copy()

# Join k=20 (4 Tables)
df_join20 = pd.read_csv("landmark_result/approx_join_centering/approx_join_seed82.csv")
df_join20 = df_join20[
    (df_join20["TopK"] == 20) &
    (df_join20["top_m"] == 25) &
    (df_join20["iProbe"] == 3) &
    (df_join20["Method"].str.contains("4"))
    ].copy()

# ============================================================
# 2. Plot: Accuracy | Distance
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharex=True)

# ---------------- Accuracy ----------------
ax = axes[0]

ax.plot(df_rand["NNDescent Iterations"], df_rand["NNDescent Accuracy"],
        linestyle=":", color=COLOR_RANDOM, marker="o", label="Random")

ax.plot(df_rpt10["NNDescent Iterations"], df_rpt10["NNDescent Accuracy"],
        linestyle="--", color=COLOR_K10, marker="o", label="Trees (k=10)")

ax.plot(df_join10["NNDescent Iterations"], df_join10["NNDescent Accuracy"],
        linestyle="-", color=COLOR_K10, marker="o", label="Tables (k=10)")

ax.plot(df_rpt20["NNDescent Iterations"], df_rpt20["NNDescent Accuracy"],
        linestyle="--", color=COLOR_K20, marker="o", label="Trees (k=20)")

ax.plot(df_join20["NNDescent Iterations"], df_join20["NNDescent Accuracy"],
        linestyle="-", color=COLOR_K20, marker="o", label="Tables (k=20)")

ax.set_title("Accuracy")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel("Recall@10")
ax.set_xticks(xticks)
ax.grid(True, linestyle=":", alpha=0.6)

# ---------------- Distance ----------------
ax = axes[1]

ax.plot(df_rand["NNDescent Iterations"],
        df_rand["Distance computation"].astype(float),
        linestyle=":", color=COLOR_RANDOM, marker="o", label="Random")

ax.plot(df_rpt10["NNDescent Iterations"],
        df_rpt10["Construction distance cost"].astype(float)
        + df_rpt10["Distance computation"].astype(float),
        linestyle="--", color=COLOR_K10, marker="o", label="Trees (k=10)")

ax.plot(df_join10["NNDescent Iterations"],
        df_join10["Construction distance cost per point"].astype(float)
        + df_join10["Distance computation"].astype(float),
        linestyle="-", color=COLOR_K10, marker="o", label="Tables (k=10)")

ax.plot(df_rpt20["NNDescent Iterations"],
        df_rpt20["Construction distance cost"].astype(float)
        + df_rpt20["Distance computation"].astype(float),
        linestyle="--", color=COLOR_K20, marker="o", label="Trees (k=20)")

ax.plot(df_join20["NNDescent Iterations"],
        df_join20["Construction distance cost per point"].astype(float)
        + df_join20["Distance computation"].astype(float),
        linestyle="-", color=COLOR_K20, marker="o", label="Tables (k=20)")

ax.set_title("Distance Cost")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel("Avg #dist/point")
ax.set_xticks(xticks)
ax.grid(True, linestyle=":", alpha=0.6)

# ============================================================
# 3. Legend（顶部，缩小间距）
# ============================================================

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center",
    ncol=5,
    frameon=False,
    bbox_to_anchor=(0.5, 1.12   ),   # <<< 收紧
    columnspacing=1.1,
    handletextpad=0.4
)

# ============================================================
# 4. Layout + Save
# ============================================================

plt.tight_layout(pad=0.6)
plt.subplots_adjust(top=0.88, left=0.10, right=0.98)

out_dir = "landmark_result/Sensitivity"
os.makedirs(out_dir, exist_ok=True)

plt.savefig(
    f"{out_dir}/landmark_k10_k20_compare.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
