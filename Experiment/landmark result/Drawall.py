import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np


# ========= basic configs =========
topk = 50
dataset_name = "landmark"

df_rpt = pd.read_csv("RPT_centering/RPT_centering_seed45.csv")
df_approx = pd.read_csv("approx_join_centering/approx_join_seed45.csv")
df_random = pd.read_csv("random_init/random_init_seed42.csv")

df_random_k = df_random[df_random["TopK"] == topk].sort_values("NNDescent Iterations")

rpt_methods = ["4 RPT", "2 RPT", "1 RPT"]
join_methods = ["4 approx_join", "2 approx_join", "1 approx_join"]

# ========= collect all m values =========
m_values = sorted(
    set(df_rpt["LeafSize"].unique()) | set(df_approx["top_m"].unique()),
    reverse=True
)

# ========= colormap for each method group =========
def get_color_map(method_num):
    if method_num == "4":
        return cm.Blues(np.linspace(0.9,0.4, len(m_values)))
    elif method_num == "2":
        return cm.Oranges(np.linspace(0.9,0.4, len(m_values)))
    elif method_num == "1":
        return cm.Greens(np.linspace(0.9,0.4, len(m_values)))


# ========= legend order =========
legend_base_order = [
    "4 HashTable", "2 HashTable", "1 HashTable",
    "4 RPT",  "2 RPT", "1 RPT",
]


# ---------------------------------------------------------
# legend sorter
# ---------------------------------------------------------
def reorder_legend_msorted(m_dict):
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    lh = {l: h for h, l in zip(handles, labels)}

    ordered_labels = []

    for base in legend_base_order:
        group = [l for l in labels if l.startswith(base)]
        group_sorted = sorted(group, key=lambda x: -m_dict[x])
        ordered_labels.extend(group_sorted)

    if "Random Init" in labels:
        ordered_labels.append("Random Init")

    ax.legend([lh[l] for l in ordered_labels], ordered_labels, fontsize=9, loc='best')


# ---------------------------------------------------------------
# FIGURE 1: DISTANCE (add construction cost)
# ---------------------------------------------------------------
plt.figure(figsize=(8, 6))
m_dict = {}

# -------- HashTable (solid) --------
for method in join_methods:
    method_num = method.split()[0]
    color_map = get_color_map(method_num)

    sub_all = df_approx[(df_approx["TopK"] == topk) & (df_approx["Method"] == method)]

    for idx, m in enumerate(m_values):
        sub = sub_all[sub_all["top_m"] == m].sort_values("NNDescent Iterations")
        if sub.empty:
            continue

        construct_cost = sub["Construction distance cost per point"].iloc[0]
        total_dist = sub["Distance computation"] + construct_cost

        label = f"{method.replace('approx_join','HashTable')}, m={m}"

        plt.plot(
            sub["NNDescent Iterations"],
            total_dist,
            linestyle="-",
            marker="o",
            color=color_map[idx],
            label=label
        )
        m_dict[label] = m


# -------- RPT (dashed) --------
for method in rpt_methods:
    method_num = method.split()[0]
    color_map = get_color_map(method_num)

    sub_all = df_rpt[(df_rpt["TopK"] == topk) & (df_rpt["Method"] == method)]

    for idx, m in enumerate(m_values):
        sub = sub_all[sub_all["LeafSize"] == m].sort_values("NNDescent Iterations")
        if sub.empty:
            continue

        construct_cost = sub["Construction distance cost"].iloc[0]
        total_dist = sub["Distance computation"] + construct_cost

        label = f"{method}, m={m}"

        plt.plot(
            sub["NNDescent Iterations"],
            total_dist,
            linestyle="--",
            marker="s",
            color=color_map[idx],
            label=label
        )
        m_dict[label] = m


# -------- Random Init --------
plt.plot(
    df_random_k["NNDescent Iterations"],
    df_random_k["Distance computation"],
    linestyle="-.",
    marker="^",
    linewidth=2.2,
    color="black",
    label="Random Init"
)
m_dict["Random Init"] = -1


plt.xlabel("NNDescent Iterations")
plt.ylabel("Distance per point")   # <-- modified
plt.title(f"{dataset_name} — Total Distance computation (TopK={topk})")
plt.grid(True)

reorder_legend_msorted(m_dict)

plt.tight_layout()
plt.savefig(f"uncen{dataset_name}_dist_total_topk{topk}_all.png", dpi=300)
plt.show()


# ---------------------------------------------------------------
# FIGURE 2: ACCURACY
# ---------------------------------------------------------------
plt.figure(figsize=(8, 6))
m_dict = {}

# -------- HashTable (solid) --------
for method in join_methods:
    method_num = method.split()[0]
    color_map = get_color_map(method_num)

    sub_all = df_approx[(df_approx["TopK"] == topk) & (df_approx["Method"] == method)]

    for idx, m in enumerate(m_values):
        sub = sub_all[sub_all["top_m"] == m].sort_values("NNDescent Iterations")
        if sub.empty:
            continue

        label = f"{method.replace('approx_join','HashTable')}, m={m}"

        plt.plot(
            sub["NNDescent Iterations"],
            sub["NNDescent Accuracy"],
            linestyle="-",
            marker="o",
            color=color_map[idx],
            label=label
        )
        m_dict[label] = m


# -------- RPT (dashed) --------
for method in rpt_methods:
    method_num = method.split()[0]
    color_map = get_color_map(method_num)

    sub_all = df_rpt[(df_rpt["TopK"] == topk) & (df_rpt["Method"] == method)]

    for idx, m in enumerate(m_values):
        sub = sub_all[sub_all["LeafSize"] == m].sort_values("NNDescent Iterations")
        if sub.empty:
            continue

        label = f"{method}, m={m}"

        plt.plot(
            sub["NNDescent Iterations"],
            sub["NNDescent Accuracy"],
            linestyle="--",
            marker="s",
            color=color_map[idx],
            label=label
        )
        m_dict[label] = m


# -------- Random --------
plt.plot(
    df_random_k["NNDescent Iterations"],
    df_random_k["NNDescent Accuracy"],
    linestyle="-.",
    marker="^",
    linewidth=2.2,
    color="black",
    label="Random Init"
)
m_dict["Random Init"] = -1

plt.xlabel("NNDescent Iterations")
plt.ylabel(f"Recall@{topk}")   # <-- modified
plt.title(f"{dataset_name} — Accuracy (Topk={topk})")
plt.grid(True)

reorder_legend_msorted(m_dict)

plt.tight_layout()
plt.savefig(f"uncen{dataset_name}_acc_topk{topk}_all.png", dpi=300)
plt.show()
