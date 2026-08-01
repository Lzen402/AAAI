import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np


# ========= 可调参数 =========
topk = 50
m_value = 100                               # ★ 固定 m
dataset_name = "landmark"              # 对应 CSV 名称


# ========= 读取 CSV =========
df_rpt = pd.read_csv("RPT_centering/RPT_centering.csv")
df_approx = pd.read_csv(f"{dataset_name}_approx_join_new.csv")
df_random = pd.read_csv(f"{dataset_name}_random.csv")

# ========= 筛选 topk 和 iteration ≤ 7 =========
df_rpt = df_rpt[(df_rpt["TopK"] == topk) & (df_rpt["NNDescent Iterations"] <= 7)]
df_approx = df_approx[(df_approx["TopK"] == topk) & (df_approx["NNDescent Iterations"] <= 7)]
df_random = df_random[(df_random["TopK"] == topk) & (df_random["NNDescent Iterations"] <= 7)]


# ========= 方法列表 =========
rpt_methods = ["4 RPT", "2 RPT", "1 RPT"]
hash_methods = ["4 HashTable", "2 HashTable", "1 HashTable"]   # ★ 新名字


# ========= legend 顺序（不用 m）=========
legend_order = [
    "4 HashTable", "2 HashTable", "1 HashTable",
    "4 RPT", "2 RPT", "1 RPT",
    "Random Init"
]


# ========= colormap（m 不显示，但颜色深浅保持一致）=========
def get_color(method_num):
    if method_num == "4":
        return cm.Blues(0.5)
    elif method_num == "2":
        return cm.Oranges(0.5)
    else:
        return cm.Greens(0.5)


# ========= legend 排序函数 =========
def reorder_legend():
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()

    lh = {l: h for l, h in zip(labels, handles)}

    ordered_labels = []

    # 分别按照优先级排序
    for base in legend_order[:-1]:
        group = [l for l in labels if l.startswith(base)]
        ordered_labels.extend(group)

    # 最后 Random Init
    if "Random Init" in labels:
        ordered_labels.append("Random Init")

    ax.legend([lh[l] for l in ordered_labels], ordered_labels, fontsize=9, loc="best")



# ============================================================
# ★ 图 1：Total Distance Computation (含 construction cost)
# ============================================================
plt.figure(figsize=(8, 6))

# ========= HashTable (JOIN) =========
for method_raw in ["4 approx_join", "2 approx_join", "1 approx_join"]:
    method_num = method_raw.split()[0]
    method = method_raw.replace("approx_join", "HashTable")

    color = get_color(method_num)

    sub = df_approx[
        (df_approx["Method"] == method_raw) &
        (df_approx["top_m"] == m_value)
        ].sort_values("NNDescent Iterations")

    if sub.empty:
        continue

    construct_cost = sub["Construction distance cost per point"].iloc[0]
    total_dist = sub["Distance computation"] + construct_cost

    label = method   # ★ legend 不显示 m

    plt.plot(
        sub["NNDescent Iterations"],
        total_dist,
        linestyle="-",
        marker="o",
        color=color,
        label=label
    )


# ========= RPT =========
for method in rpt_methods:
    method_num = method.split()[0]

    color = get_color(method_num)

    sub = df_rpt[
        (df_rpt["Method"] == method) &
        (df_rpt["LeafSize"] == m_value)
        ].sort_values("NNDescent Iterations")

    if sub.empty:
        continue

    construct_cost = sub["Construction distance cost"].iloc[0]
    total_dist = sub["Distance computation"] + construct_cost

    plt.plot(
        sub["NNDescent Iterations"],
        total_dist,
        linestyle="--",
        marker="s",
        color=color,
        label=method
    )


# ========= Random Init =========
plt.plot(
    df_random["NNDescent Iterations"],
    df_random["Distance computation"],
    linestyle="-.",
    marker="^",
    linewidth=2.2,
    color="black",
    label="Random Init"
)

plt.xlabel("NNDescent Iterations")
plt.ylabel("Dist per point ")
plt.title(f"{dataset_name} — Total Distance computation (TopK={topk}, m={m_value})")
plt.grid(True)

reorder_legend()

plt.tight_layout()
plt.savefig(f"{dataset_name}_dist_topk{topk}_m{m_value}.png", dpi=300)
plt.show()



# ============================================================
# ★ 图 2：Accuracy (Recall@k)
# ============================================================
plt.figure(figsize=(8, 6))

# ========= HashTable =========
for method_raw in ["4 approx_join", "2 approx_join", "1 approx_join"]:
    method_num = method_raw.split()[0]
    method = method_raw.replace("approx_join", "HashTable")

    color = get_color(method_num)

    sub = df_approx[
        (df_approx["Method"] == method_raw) &
        (df_approx["top_m"] == m_value)
        ].sort_values("NNDescent Iterations")

    if sub.empty:
        continue

    label = method

    plt.plot(
        sub["NNDescent Iterations"],
        sub["NNDescent Accuracy"],
        linestyle="-",
        marker="o",
        color=color,
        label=label
    )


# ========= RPT =========
for method in rpt_methods:
    method_num = method.split()[0]
    color = get_color(method_num)

    sub = df_rpt[
        (df_rpt["Method"] == method) &
        (df_rpt["LeafSize"] == m_value)
        ].sort_values("NNDescent Iterations")

    if sub.empty:
        continue

    plt.plot(
        sub["NNDescent Iterations"],
        sub["NNDescent Accuracy"],
        linestyle="--",
        marker="s",
        color=color,
        label=method
    )


# ========= Random Init =========
plt.plot(
    df_random["NNDescent Iterations"],
    df_random["NNDescent Accuracy"],
    linestyle="-.",
    marker="^",
    linewidth=2.2,
    color="black",
    label="Random Init"
)

plt.xlabel("NNDescent Iterations")
plt.ylabel(f"Recall@{topk}")
plt.title(f"{dataset_name} — Accuracy (Topk={topk}, m={m_value})")
plt.grid(True)

reorder_legend()

plt.tight_layout()
plt.savefig(f"{dataset_name}_acc_topk{topk}_m{m_value}.png", dpi=300)
plt.show()
