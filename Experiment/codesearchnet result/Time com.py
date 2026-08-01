import pandas as pd
import matplotlib.pyplot as plt


t_sort_acc = 3      # ★ Accuracy 图按第 t_sort_acc 次 iteration 排序
t_sort_dist = 10     # ★ Distance 图按第 t_sort_dist 次 iteration 排序


df_rpt = pd.read_csv("RPT.csv")
df_approx = pd.read_csv("codesearchnet_approx_join_new.csv")
df_random = pd.read_csv("codesearchnet_random.csv")


topk = 50
m_value = 2*topk        # ★★★ 所有对比的参数，只改这里即可 ★★★

dataset_name = df_rpt["Dataset"].iloc[0]


df_random_k = df_random[df_random["TopK"] == topk].sort_values("NNDescent Iterations")


rpt_methods = ["4 RPT", "2 RPT", "1 RPT"]
join_methods = ["4 approx_join", "2 approx_join", "1 approx_join"]




def get_value_at_t(sub, column, t_sort):
    """
    column: "NNDescent Accuracy" 或 "Distance computation"
    返回第 t_sort 次 iteration 的值；如果没有则取最后一次
    """
    row = sub[sub["NNDescent Iterations"] == t_sort]
    if not row.empty:
        return row[column].iloc[0]
    else:
        return sub[column].iloc[-1]


def reorder_legend_by_metric(metric_dict):
    """
    metric_dict: {label -> metric_value}
    按 metric_value（大→小）排序 legend
    """
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()

    items = []
    for h, l in zip(handles, labels):
        metric = metric_dict.get(l, -1)
        items.append((h, l, metric))

    # 按 metric 值降序排列
    items.sort(key=lambda x: -x[2])

    new_handles = [x[0] for x in items]
    new_labels = [x[1] for x in items]
    ax.legend(new_handles, new_labels, loc="best")




plt.figure(figsize=(8, 6))
dist_metric = {}  # 保存 “第 t_sort_dist 次 distance 值”

# ---- RPT ----
for method in rpt_methods:
    sub = df_rpt[
        (df_rpt["TopK"] == topk) &
        (df_rpt["Method"] == method) &
        (df_rpt["LeafSize"] == m_value)
        ].sort_values("NNDescent Iterations")

    if sub.empty:
        continue

    label = f"{method}  m={m_value}"

    plt.plot(
        sub["NNDescent Iterations"],
        sub["Distance computation"],
        marker="o",
        linestyle="-",
        label=label
    )

    dist_metric[label] = get_value_at_t(sub, "Distance computation", t_sort_dist)


# ---- JOIN ----
for method in join_methods:
    sub = df_approx[
        (df_approx["TopK"] == topk) &
        (df_approx["Method"] == method) &
        (df_approx["top_m"] == m_value)
        ].sort_values("NNDescent Iterations")

    if sub.empty:
        continue

    label = f"{method.replace('approx_join','JOIN')}  m={m_value}"

    plt.plot(
        sub["NNDescent Iterations"],
        sub["Distance computation"],
        marker="s",
        linestyle="--",
        label=label
    )

    dist_metric[label] = get_value_at_t(sub, "Distance computation", t_sort_dist)


# ---- Random Init ----
label_random = "Random Init"
plt.plot(
    df_random_k["NNDescent Iterations"],
    df_random_k["Distance computation"],
    color="black",
    marker="^",
    linestyle="-.",
    linewidth=2.5,
    label=label_random
)
dist_metric[label_random] = get_value_at_t(df_random_k, "Distance computation", t_sort_dist)


plt.xlabel("NNDescent Iterations")
plt.ylabel("Distance computation")
plt.title(f"{dataset_name} — Distance Computation (TopK={topk}, m={m_value})")

# ★★ 按 t_sort_dist 指定的 iteration 进行降序排序 ★★
reorder_legend_by_metric(dist_metric)

plt.grid(True)
plt.tight_layout()
outfile = f"{dataset_name}_dist_m{m_value}_topk{topk}.png"
plt.savefig(outfile, dpi=300)
print("Saved:", outfile)
plt.show()



# ============================================================
# 图 2：Accuracy（按第 t_sort_acc 次 accuracy 排序）
# ============================================================

plt.figure(figsize=(8, 6))
acc_metric = {}  # 保存 “第 t_sort_acc 次 accuracy 值”

# ---- RPT ----
for method in rpt_methods:
    sub = df_rpt[
        (df_rpt["TopK"] == topk) &
        (df_rpt["Method"] == method) &
        (df_rpt["LeafSize"] == m_value)
        ].sort_values("NNDescent Iterations")

    if sub.empty:
        continue

    label = f"{method}  m={m_value}"

    plt.plot(
        sub["NNDescent Iterations"],
        sub["NNDescent Accuracy"],
        marker="o",
        linestyle="-",
        label=label
    )
    acc_metric[label] = get_value_at_t(sub, "NNDescent Accuracy", t_sort_acc)


# ---- JOIN ----
for method in join_methods:
    sub = df_approx[
        (df_approx["TopK"] == topk) &
        (df_approx["Method"] == method) &
        (df_approx["top_m"] == m_value)
        ].sort_values("NNDescent Iterations")

    if sub.empty:
        continue

    label = f"{method.replace('approx_join','JOIN')}  m={m_value}"

    plt.plot(
        sub["NNDescent Iterations"],
        sub["NNDescent Accuracy"],
        marker="s",
        linestyle="--",
        label=label
    )

    acc_metric[label] = get_value_at_t(sub, "NNDescent Accuracy", t_sort_acc)


# ---- Random Init ----
plt.plot(
    df_random_k["NNDescent Iterations"],
    df_random_k["NNDescent Accuracy"],
    color="black",
    marker="^",
    linestyle="-.",
    linewidth=2.5,
    label="Random Init"
)
acc_metric["Random Init"] = get_value_at_t(df_random_k, "NNDescent Accuracy", t_sort_acc)


plt.xlabel("NNDescent Iterations")
plt.ylabel("Accuracy")
plt.title(f"{dataset_name} — NNDescent Accuracy (TopK={topk}, m={m_value})")

# ★★ 按 t_sort_acc 指定 iteration 的 accuracy 排序 legend ★★
reorder_legend_by_metric(acc_metric)

plt.grid(True)
plt.tight_layout()
outfile = f"{dataset_name}_acc_m{m_value}_topk{topk}.png"
plt.savefig(outfile, dpi=300)
print("Saved:", outfile)
plt.show()
