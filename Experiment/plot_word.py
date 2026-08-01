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

xticks = [0, 2, 4, 6,8,10]

COLOR_RANDOM = "black"
COLOR_RPT = "#1f77b4"
COLOR_RPL = "#d62728"
COLOR_ANNOY = "#2ca02c"

# ============================================================
# Load CSV
# ============================================================

# ---------------- Random ----------------

df_rand = pd.read_csv(
    "Word result/random_init/random_init_seed46.csv"
)

df_rand = df_rand[
    df_rand["TopK"] == 50
    ].copy()

# ---------------- RPT ----------------

df_rpt = pd.read_csv(
    "Word result/RPT_centering/RPT_centering_seed72_50NN.csv"
)

df_rpt = df_rpt[
    (df_rpt["TopK"] == 50) &
    (df_rpt["LeafSize"] == 25) &
    (df_rpt["Method"].str.contains("8"))
    ].copy()

# ---------------- RPL ----------------

df_rpl = pd.read_csv(
    "Word_result/approx_join_centering/approx_join_seed72_50NN.csv"
)

df_rpl = df_rpl[
    (df_rpl["TopK"] == 50) &
    (df_rpl["top_m"] == 25) &
    (df_rpl["iProbe"] == 3) &
    (df_rpl["Method"].str.contains("8"))
    ].copy()

# ---------------- Annoy ----------------

df_annoy = pd.read_csv(
    "Annoy_NNDescent_L2all.csv"
)

df_annoy = df_annoy[
    (df_annoy["Dataset"] == "Word") &
    (df_annoy["L"] == 8) &
    (df_annoy["search_k"] == 200)
    ].copy()

# ============================================================
# Figure
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(6.8,2.6),
    sharex=True
)
# ============================================================
# Recall
# ============================================================

ax = axes[0]

# Random
ax.plot(
    df_rand["NNDescent Iterations"],
    df_rand["NNDescent Accuracy"],
    linestyle="-.",
    color=COLOR_RANDOM,
    marker="o",
    label="Random"
)

# RPT
ax.plot(
    df_rpt["NNDescent Iterations"],
    df_rpt["NNDescent Accuracy"],
    linestyle="--",
    color=COLOR_RPT,
    marker="s",
    label="RPT"
)

# RPL
ax.plot(
    df_rpl["NNDescent Iterations"],
    df_rpl["NNDescent Accuracy"],
    linestyle="-",
    color=COLOR_RPL,
    marker="D",
    label="RPL"
)

# Annoy
ax.plot(
    df_annoy["NNDescent Iterations"],
    df_annoy["NNDescent Accuracy"],
    linestyle=":",
    color=COLOR_ANNOY,
    marker="o",
    label="Annoy"
)

ax.set_title("Recall")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel("Recall@50")

ax.set_xticks(xticks)
ax.set_ylim(0, 1.0)
ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])

ax.grid(
    True,
    linestyle=":",
    alpha=0.6
)
# ============================================================
# Distance Cost
# ============================================================

ax = axes[1]

# Random
ax.plot(
    df_rand["NNDescent Iterations"],
    df_rand["Distance computation"].astype(float),
    linestyle="-.",
    color=COLOR_RANDOM,
    marker="o",
    label="Random"
)

# RPT
ax.plot(
    df_rpt["NNDescent Iterations"],
    (
            df_rpt["Construction distance cost"].astype(float)
            + df_rpt["Distance computation"].astype(float)
    ),
    linestyle="--",
    color=COLOR_RPT,
    marker="s",
    label="RPT"
)

# RPL
ax.plot(
    df_rpl["NNDescent Iterations"],
    (
            df_rpl["Construction distance cost per point"].astype(float)
            + df_rpl["Distance computation"].astype(float)
    ),
    linestyle="-",
    color=COLOR_RPL,
    marker="D",
    label="RPL"
)

# Annoy
ax.plot(
    df_annoy["NNDescent Iterations"],
    df_annoy["Distance computation"].astype(float),
    linestyle=":",
    color=COLOR_ANNOY,
    marker="o",
    label="Annoy"
)

ax.set_title("Distance Cost")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel("Avg #dist/point")

ax.set_xticks(xticks)
ax.set_ylim(bottom=0)

ax.grid(
    True,
    linestyle=":",
    alpha=0.6
)

# ============================================================
# Legend
# ============================================================

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=False,
    bbox_to_anchor=(0.5, 1.12),
    columnspacing=1.0,
    handletextpad=0.4
)

# ============================================================
# Layout
# ============================================================

plt.tight_layout(pad=0.6)

plt.subplots_adjust(
    top=0.88,
    left=0.10,
    right=0.98
)

# ============================================================
# Save
# ============================================================

out_dir = "approximation_ratio"

os.makedirs(
    out_dir,
    exist_ok=True
)

plt.savefig(
    f"{out_dir}/word_compare.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()