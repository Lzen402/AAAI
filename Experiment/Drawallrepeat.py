import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import re

# ============================================================
# =============== 1. 参数区（只改这里） ======================
# ============================================================
# dataset = "Glove"
dataset = "codesearchnet"
# dataset = "Word"
# dataset = "landmark"
topk = 20
m_value = 25

join_seeds   = range(82, 86)   # approx_join: seed62–65
rpt_seeds    = range(82, 86)   # RPT: seed62–65
random_seeds = [46]

USE_CI = False   # False = Mean ± Std | True = Mean ± 95% CI

# ================== 目录（严格按你原来的） =================
BASE_JOIN = f"{dataset}_result"
BASE_RPT  = f"{dataset} result"
BASE_SAVE = f"{dataset} result/figure"

os.makedirs(BASE_SAVE, exist_ok=True)

# ============================================================
# =============== 2. 工具函数 ================================
# ============================================================
def load_seeds(csv_list):
    dfs = []
    for p in csv_list:
        df = pd.read_csv(p)

        m = re.search(r"seed(\d+)", p)
        if m is None:
            raise ValueError(f"Cannot parse seed from filename: {p}")

        seed = int(m.group(1))
        df["seed"] = seed
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def mean_std_by_iter(df, value_col):
    return (
        df.groupby("NNDescent Iterations")[value_col]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("NNDescent Iterations")
    )


def parse_repeat(method_str):
    # e.g. "4 approx_join", "8 RPT"
    m = re.match(r"\s*(\d+)\s+", str(method_str))
    return int(m.group(1)) if m else None

# ============================================================
# =============== 3. 读入 CSV（严格路径） ===================
# ============================================================
df_join = load_seeds([
    f"{BASE_JOIN}/approx_join_centering/approx_join_seed{s}.csv"
    for s in join_seeds
])

df_rpt = load_seeds([
    f"{BASE_RPT}/RPT_centering/RPT_centering_seed{s}.csv"
    for s in rpt_seeds
])

df_rand = load_seeds([
    f"{BASE_RPT}/random_init/random_init_seed{s}.csv"
    for s in random_seeds
])

df_join["repeat"] = df_join["Method"].apply(parse_repeat)
df_rpt["repeat"]  = df_rpt["Method"].apply(parse_repeat)

# ============================================================
# =============== 4. 图 1：Distance =========================
# ============================================================
plt.figure(figsize=(8, 6))

# -------- HashTable --------
for r in sorted(df_join["repeat"].dropna().unique()):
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
    band = stats["std"]

    if USE_CI:
        n = sub["seed"].nunique()
        band = 1.96 * band / np.sqrt(n)

    plt.plot(
        stats["NNDescent Iterations"],
        stats["mean"],
        linewidth=2,
        label=f"{r} HashTable"
    )
    plt.fill_between(
        stats["NNDescent Iterations"],
        stats["mean"] - band,
        stats["mean"] + band,
        alpha=0.25
    )

# -------- RPT --------
for r in sorted(df_rpt["repeat"].dropna().unique()):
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
    band = stats["std"]

    if USE_CI:
        n = sub["seed"].nunique()
        band = 1.96 * band / np.sqrt(n)

    plt.plot(
        stats["NNDescent Iterations"],
        stats["mean"],
        linestyle="--",
        linewidth=2,
        label=f"{r} RPT"
    )
    plt.fill_between(
        stats["NNDescent Iterations"],
        stats["mean"] - band,
        stats["mean"] + band,
        alpha=0.25
    )

# -------- Random --------
sub = df_rand[df_rand["TopK"] == topk]
stats = mean_std_by_iter(sub, "Distance computation")
band = stats["std"]

if USE_CI:
    n = sub["seed"].nunique()
    band = 1.96 * band / np.sqrt(n)

plt.plot(
    stats["NNDescent Iterations"],
    stats["mean"],
    "-.",
    color="black",
    linewidth=2,
    label="Random Init"
)
plt.fill_between(
    stats["NNDescent Iterations"],
    stats["mean"] - band,
    stats["mean"] + band,
    color="black",
    alpha=0.2
)

plt.xlabel("NNDescent Iterations")
plt.ylabel("Distance per point")
plt.title(
    f"{dataset} — Distance (Mean ± {'CI' if USE_CI else 'Std'}, k={topk}, m={m_value})"
)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    # f"{BASE_SAVE}/{dataset}_distance_k{topk}_m{m_value}.png",
    f"{BASE_SAVE}/{dataset}_distance_recall@20_m{m_value}.png",
    dpi=300
)
plt.show()

# ============================================================
# =============== 5. 图 2：Accuracy =========================
# ============================================================
plt.figure(figsize=(8, 6))

# -------- HashTable --------
for r in sorted(df_join["repeat"].dropna().unique()):
    sub = df_join[
        (df_join["repeat"] == r) &
        (df_join["TopK"] == topk) &
        (df_join["top_m"] == m_value)
        ]

    if sub.empty:
        continue

    stats = mean_std_by_iter(sub, "NNDescent Accuracy")
    band = stats["std"]

    if USE_CI:
        n = sub["seed"].nunique()
        band = 1.96 * band / np.sqrt(n)

    plt.plot(
        stats["NNDescent Iterations"],
        stats["mean"],
        linewidth=2,
        label=f"{r} HashTable"
    )
    plt.fill_between(
        stats["NNDescent Iterations"],
        stats["mean"] - band,
        stats["mean"] + band,
        alpha=0.25
    )

# -------- RPT --------
for r in sorted(df_rpt["repeat"].dropna().unique()):
    sub = df_rpt[
        (df_rpt["repeat"] == r) &
        (df_rpt["TopK"] == topk) &
        (df_rpt["LeafSize"] == m_value)
        ]

    if sub.empty:
        continue

    stats = mean_std_by_iter(sub, "NNDescent Accuracy")
    band = stats["std"]

    if USE_CI:
        n = sub["seed"].nunique()
        band = 1.96 * band / np.sqrt(n)

    plt.plot(
        stats["NNDescent Iterations"],
        stats["mean"],
        linestyle="--",
        linewidth=2,
        label=f"{r} RPT"
    )
    plt.fill_between(
        stats["NNDescent Iterations"],
        stats["mean"] - band,
        stats["mean"] + band,
        alpha=0.25
    )

# -------- Random --------
sub = df_rand[df_rand["TopK"] == topk]
stats = mean_std_by_iter(sub, "NNDescent Accuracy")
band = stats["std"]

if USE_CI:
    n = sub["seed"].nunique()
    band = 1.96 * band / np.sqrt(n)

plt.plot(
    stats["NNDescent Iterations"],
    stats["mean"],
    "-.",
    color="black",
    linewidth=2,
    label="Random Init"
)
plt.fill_between(
    stats["NNDescent Iterations"],
    stats["mean"] - band,
    stats["mean"] + band,
    color="black",
    alpha=0.2
)

plt.xlabel("NNDescent Iterations")
# plt.ylabel(f"Recall@{topk}")
plt.ylabel(f"Recall@10")
plt.title(
    f"{dataset} — Accuracy (Mean ± {'CI' if USE_CI else 'Std'}, k={topk}, m={m_value})"
)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    # f"{BASE_SAVE}/{dataset}_accuracy_k{topk}_m{m_value}.png",
    f"{BASE_SAVE}/{dataset}_accuracy_recall@20_m{m_value}.png",
    dpi=300
)
plt.show()
