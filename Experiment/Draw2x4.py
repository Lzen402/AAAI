import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import re
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix",

    "font.size": 16,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,

    "lines.linewidth": 1.6,
    "lines.markersize": 6,
})

# ============================================================
# 1. Global Config
# ============================================================

datasets = ["Word", "Glove", "codesearchnet", "landmark"]
topk = 50
m_value = 25

#k=20
# join_seeds   = range(82, 86)
# rpt_seeds    = range(82, 86)
# random_seeds = range(42, 46)
#k=50
join_seeds   = range(72, 76)
rpt_seeds    = range(72, 76)
random_seeds = range(42, 46)

USE_CI = False

BASE_SAVE = "mainresults"
os.makedirs(BASE_SAVE, exist_ok=True)

# ✅ 固定 x 轴刻度（所有子图统一）
XTICKS = np.arange(0, 11, 2)   # 0,2,4,6,8,10

# ============================================================
# 2. Style
# ============================================================

REPEAT_ORDER = [8, 4, 1]

COLOR_HASH = "#d62728"
COLOR_RPT  = "#1f77b4"
COLOR_RAND = "#000000"

MARKER = {1: "o", 4: "^", 8: "D"}

LINESTYLE_HASH = {1: "-", 4: "-", 8: "-"}
LINESTYLE_RPT  = {1: "--", 4: "--", 8: "--"}

ALPHA_HASH = 0.15
ALPHA_RPT  = 0.12
ALPHA_RAND = 0.15

# ============================================================
# 3. Helper Functions
# ============================================================

def load_seeds(csv_list):
    dfs = []
    for p in csv_list:
        df = pd.read_csv(p)
        m = re.search(r"seed(\d+)", p)
        df["seed"] = int(m.group(1))
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def mean_std_by_iter(df, col):
    return (
        df.groupby("NNDescent Iterations")[col]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("NNDescent Iterations")
    )

def band_from_stats(stats, n_runs, use_ci):
    band = stats["std"].to_numpy()
    if use_ci and n_runs > 1:
        band = 1.96 * band / np.sqrt(n_runs)
    return band

def parse_repeat(s):
    m = re.match(r"\s*(\d+)\s+", str(s))
    return int(m.group(1)) if m else None

def dataset_title(name):
    return {
        "codesearchnet": "CodeSearchNet",
        "landmark": "Landmark-DINO",
        "Glove": "GloVe-200",
        "Word": "Word2Vec-300"
    }.get(name, name)

def tree_label(r: int) -> str:
    return f"{r} Tree" if r == 1 else f"{r} Trees"

def table_label(r: int) -> str:
    return f"{r} Table" if r == 1 else f"{r} Tables"

# ============================================================
# 4. Load Data
# ============================================================

data = {}

for dataset in datasets:
    BASE_JOIN = f"{dataset}_result"
    BASE_RPT  = f"{dataset} result"

    df_join = load_seeds([
        f"{BASE_JOIN}/approx_join_centering/approx_join_seed{s}_50NN.csv"
        for s in join_seeds
    ])
    df_rpt = load_seeds([
        f"{BASE_RPT}/RPT_centering/RPT_centering_seed{s}_50NN.csv"
        for s in rpt_seeds
    ])
    df_rand = load_seeds([
        f"{BASE_RPT}/random_init/random_init_seed{s}.csv"
        for s in random_seeds
    ])

    df_join["repeat"] = df_join["Method"].apply(parse_repeat)
    df_rpt["repeat"]  = df_rpt["Method"].apply(parse_repeat)

    data[dataset] = (df_join, df_rpt, df_rand)

# ============================================================
# 5. Combined Figure: 2 × 4
# ============================================================

fig, axes = plt.subplots(2, 4, figsize=(18, 6.4))

legend_handles = None
legend_labels = None

for col, dataset in enumerate(datasets):
    df_join, df_rpt, df_rand = data[dataset]

    # =========================
    # Row 0: Accuracy
    # =========================
    ax = axes[0, col]

    # Random
    sub = df_rand[df_rand["TopK"] == topk]
    stats = mean_std_by_iter(sub, "NNDescent Accuracy")
    band = band_from_stats(stats, sub["seed"].nunique(), USE_CI)

    ax.fill_between(
        stats["NNDescent Iterations"],
        stats["mean"] - band,
        stats["mean"] + band,
        color=COLOR_RAND, alpha=ALPHA_RAND
    )
    ax.plot(
        stats["NNDescent Iterations"], stats["mean"],
        color=COLOR_RAND, linestyle="-.", label="Random Init"
    )

    # RPT
    for r in REPEAT_ORDER:
        sub = df_rpt[
            (df_rpt["repeat"] == r) &
            (df_rpt["TopK"] == topk) &
            (df_rpt["LeafSize"] == m_value)
            ]
        if sub.empty:
            continue

        stats = mean_std_by_iter(sub, "NNDescent Accuracy")
        band = band_from_stats(stats, sub["seed"].nunique(), USE_CI)

        ax.fill_between(
            stats["NNDescent Iterations"],
            stats["mean"] - band,
            stats["mean"] + band,
            color=COLOR_RPT, alpha=ALPHA_RPT
        )
        ax.plot(
            stats["NNDescent Iterations"], stats["mean"],
            color=COLOR_RPT, linestyle="--", marker=MARKER[r],
            label=tree_label(r)
        )

    # Hash
    for r in REPEAT_ORDER:
        sub = df_join[
            (df_join["repeat"] == r) &
            (df_join["TopK"] == topk) &
            (df_join["top_m"] == m_value)
            ]
        if sub.empty:
            continue

        stats = mean_std_by_iter(sub, "NNDescent Accuracy")
        band = band_from_stats(stats, sub["seed"].nunique(), USE_CI)

        ax.fill_between(
            stats["NNDescent Iterations"],
            stats["mean"] - band,
            stats["mean"] + band,
            color=COLOR_HASH, alpha=ALPHA_HASH
        )
        ax.plot(
            stats["NNDescent Iterations"], stats["mean"],
            color=COLOR_HASH, linestyle="-", marker=MARKER[r],
            label=table_label(r)
        )

    # ax.set_title(dataset_title(dataset))
    # if col == 0:
    #     ax.set_ylabel(f"Recall@{topk}")
    #
    # ax.set_xticks(XTICKS)
    # ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    # ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    # ax.grid(True, linestyle=":", alpha=0.6)


    ax.set_title(dataset_title(dataset))
    if col == 0:
        ax.set_ylabel(f"Recall@{topk}")

    # ax.set_xticks(XTICKS)
    # ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    # ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    # ax.grid(True, linestyle=":", alpha=0.6)

    ax.set_xticks(XTICKS)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))

    # ===== Fix Recall y-axis to match CodeSearchNet/Landmark =====
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    ax.grid(True, linestyle=":", alpha=0.6)

    # =========================
    # Row 1: Distance
    # =========================
    ax = axes[1, col]

    # Random
    sub = df_rand[df_rand["TopK"] == topk]
    stats = mean_std_by_iter(sub, "Distance computation")
    band = band_from_stats(stats, sub["seed"].nunique(), USE_CI)

    ax.fill_between(
        stats["NNDescent Iterations"],
        stats["mean"] - band,
        stats["mean"] + band,
        color=COLOR_RAND, alpha=ALPHA_RAND
    )
    ax.plot(
        stats["NNDescent Iterations"], stats["mean"],
        color=COLOR_RAND, linestyle="-.", label="Random Init"
    )

    # RPT
    for r in REPEAT_ORDER:
        sub = df_rpt[
            (df_rpt["repeat"] == r) &
            (df_rpt["TopK"] == topk) &
            (df_rpt["LeafSize"] == m_value)
            ].copy()
        if sub.empty:
            continue

        sub["TotalDistance"] = (
                sub["Distance computation"] +
                sub["Construction distance cost"]
        )

        stats = mean_std_by_iter(sub, "TotalDistance")
        band = band_from_stats(stats, sub["seed"].nunique(), USE_CI)

        ax.fill_between(
            stats["NNDescent Iterations"],
            stats["mean"] - band,
            stats["mean"] + band,
            color=COLOR_RPT, alpha=ALPHA_RPT
        )
        ax.plot(
            stats["NNDescent Iterations"], stats["mean"],
            color=COLOR_RPT, linestyle="--", marker=MARKER[r],
            label=tree_label(r)
        )

    # Hash
    for r in REPEAT_ORDER:
        sub = df_join[
            (df_join["repeat"] == r) &
            (df_join["TopK"] == topk) &
            (df_join["top_m"] == m_value)
            ].copy()
        if sub.empty:
            continue

        sub["TotalDistance"] = (
                sub["Distance computation"] +
                sub["Construction distance cost per point"]
        )

        stats = mean_std_by_iter(sub, "TotalDistance")
        band = band_from_stats(stats, sub["seed"].nunique(), USE_CI)

        ax.fill_between(
            stats["NNDescent Iterations"],
            stats["mean"] - band,
            stats["mean"] + band,
            color=COLOR_HASH, alpha=ALPHA_HASH
        )
        ax.plot(
            stats["NNDescent Iterations"], stats["mean"],
            color=COLOR_HASH, linestyle="-", marker=MARKER[r],
            label=table_label(r)
        )

    if col == 0:
        ax.set_ylabel("Avg #dist/point")

    ax.set_xlabel("NNDescent Iteration")
    ax.set_xticks(XTICKS)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.6)

    if col == 0 and legend_handles is None:
        legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()

# ============================================================
# Layout + Legend
# ============================================================

fig.subplots_adjust(
    left=0.07, right=0.995,
    bottom=0.10, top=0.86,
    wspace=0.25, hspace=0.18
)

fig.legend(
    legend_handles,
    legend_labels,
    loc="upper center",
    ncol=len(legend_labels),
    frameon=False,
    bbox_to_anchor=(0.5, 0.98)
)

plt.savefig(f"{BASE_SAVE}/main_k{topk}_m{m_value}_2x41.png", dpi=300)
plt.show()
