import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# ============================================================
# =============== 1. 用户只需改这里 ==========================
# ============================================================
dataset = "Glove"
topk = 10
m_value = 100
seeds = [42]

# ============================================================
# =============== 2. 工具函数 ================================
# ============================================================
def load_seeds(csv_list):
    dfs = []
    for p in csv_list:
        df = pd.read_csv(p)
        seed = int(p.split("seed")[-1].split(".")[0])
        df["seed"] = seed
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def mean_std_by_iter(df, value_col):
    return (
        df
        .groupby("NNDescent Iterations")[value_col]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("NNDescent Iterations")
    )


def get_color(num):
    if num == "4":
        return cm.Blues(0.6)
    elif num == "2":
        return cm.Oranges(0.6)
    else:
        return cm.Greens(0.6)

legend_order = [
    "4 HashTable", "2 HashTable", "1 HashTable",
    "4 RPT", "2 RPT", "1 RPT",
    "Random Init"
]

# ============================================================
# =============== 3. 读入所有 seed ===========================
# ============================================================
df_approx = load_seeds([
    f"{dataset} result/approx_join_centering/approx_join_seed{s}.csv"
    for s in seeds
])

df_rpt = load_seeds([
    f"{dataset} result/RPT_centering/RPT_centering_seed{s}.csv"
    for s in seeds
])

df_random = load_seeds([
    f"{dataset} result/random_init/random_init_seed{s}.csv"
    for s in seeds
])

# ============================================================
# =============== 4. 图 1：Distance（mean ± std） ============
# ============================================================
plt.figure(figsize=(8, 6))

# ---- HashTable ----
for method_raw in ["4 approx_join", "2 approx_join", "1 approx_join"]:
    num = method_raw.split()[0]
    color = get_color(num)
    label = method_raw.replace("approx_join", "HashTable")

    sub = df_approx[
        (df_approx["Method"] == method_raw) &
        (df_approx["TopK"] == topk) &
        (df_approx["top_m"] == m_value)
        ]
    if sub.empty:
        continue

    sub = sub.copy()
    sub["TotalDistance"] = (
            sub["Distance computation"]
            + sub["Construction distance cost per point"]
    )

    stats = mean_std_by_iter(sub, "TotalDistance")
    x, y, y_std = stats["NNDescent Iterations"], stats["mean"], stats["std"]

    plt.plot(x, y, "-", color=color, linewidth=2, label=label)
    plt.fill_between(x, y - y_std, y + y_std, color=color, alpha=0.25)

# ---- RPT ----
for method in ["4 RPT", "2 RPT", "1 RPT"]:
    num = method.split()[0]
    color = get_color(num)

    sub = df_rpt[
        (df_rpt["Method"] == method) &
        (df_rpt["TopK"] == topk) &
        (df_rpt["LeafSize"] == m_value)
        ]
    if sub.empty:
        continue

    sub = sub.copy()
    sub["TotalDistance"] = (
            sub["Distance computation"]
            + sub["Construction distance cost"]
    )

    stats = mean_std_by_iter(sub, "TotalDistance")
    x, y, y_std = stats["NNDescent Iterations"], stats["mean"], stats["std"]

    plt.plot(x, y, "--", color=color, linewidth=2, label=method)
    plt.fill_between(x, y - y_std, y + y_std, color=color, alpha=0.25)

# ---- Random Init ----
sub = df_random[df_random["TopK"] == topk].copy()
sub["TotalDistance"] = sub["Distance computation"]

stats = mean_std_by_iter(sub, "TotalDistance")
x, y, y_std = stats["NNDescent Iterations"], stats["mean"], stats["std"]

plt.plot(x, y, "-.", color="black", linewidth=2.5, label="Random Init")
plt.fill_between(x, y - y_std, y + y_std, color="black", alpha=0.2)

# ---- legend & layout ----
ax = plt.gca()
handles, labels = ax.get_legend_handles_labels()
lookup = {l: h for l, h in zip(labels, handles)}

plt.legend(
    [lookup[l] for l in legend_order if l in lookup],
    [l for l in legend_order if l in lookup],
    fontsize=9
)

plt.xlabel("NNDescent Iterations")
plt.ylabel("Distance per point")
plt.title(f"{dataset} — Distance (mean ± std, TopK={topk}, m={m_value})")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{dataset}_distance_mean_std_topk{topk}_m{m_value}.png", dpi=300)
plt.show()

# ============================================================
# =============== 5. 图 2：Accuracy（mean ± std） ============
# ============================================================
plt.figure(figsize=(8, 6))

# ---- HashTable ----
for method_raw in ["4 approx_join", "2 approx_join", "1 approx_join"]:
    num = method_raw.split()[0]
    color = get_color(num)
    label = method_raw.replace("approx_join", "HashTable")

    sub = df_approx[
        (df_approx["Method"] == method_raw) &
        (df_approx["TopK"] == topk) &
        (df_approx["top_m"] == m_value)
        ]
    if sub.empty:
        continue

    stats = mean_std_by_iter(sub, "NNDescent Accuracy")
    x, y, y_std = stats["NNDescent Iterations"], stats["mean"], stats["std"]

    plt.plot(x, y, "-", color=color, linewidth=2, label=label)
    plt.fill_between(x, y - y_std, y + y_std, color=color, alpha=0.25)

# ---- RPT ----
for method in ["4 RPT", "2 RPT", "1 RPT"]:
    num = method.split()[0]
    color = get_color(num)

    sub = df_rpt[
        (df_rpt["Method"] == method) &
        (df_rpt["TopK"] == topk) &
        (df_rpt["LeafSize"] == m_value)
        ]
    if sub.empty:
        continue

    stats = mean_std_by_iter(sub, "NNDescent Accuracy")
    x, y, y_std = stats["NNDescent Iterations"], stats["mean"], stats["std"]

    plt.plot(x, y, "--", color=color, linewidth=2, label=method)
    plt.fill_between(x, y - y_std, y + y_std, color=color, alpha=0.25)

# ---- Random Init ----
sub = df_random[df_random["TopK"] == topk]
stats = mean_std_by_iter(sub, "NNDescent Accuracy")
x, y, y_std = stats["NNDescent Iterations"], stats["mean"], stats["std"]

plt.plot(x, y, "-.", color="black", linewidth=2.5, label="Random Init")
plt.fill_between(x, y - y_std, y + y_std, color="black", alpha=0.2)

# ---- legend & layout ----
ax = plt.gca()
handles, labels = ax.get_legend_handles_labels()
lookup = {l: h for l, h in zip(labels, handles)}

plt.legend(
    [lookup[l] for l in legend_order if l in lookup],
    [l for l in legend_order if l in lookup],
    fontsize=9
)

plt.xlabel("NNDescent Iterations")
plt.ylabel(f"Recall@{topk}")
plt.title(f"{dataset} — Accuracy (mean ± std, TopK={topk}, m={m_value})")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{dataset}_accuracy_mean_std_topk{topk}_m{m_value}.png", dpi=300)
plt.show()
