import pandas as pd
import matplotlib.pyplot as plt

# ========= 读取数据 =========
rpt_path = "RPT_new.csv"
join_path = "Glove_approx_join_new.csv"



df_rpt = pd.read_csv(rpt_path)
df_join = pd.read_csv(join_path)

# ========= 参数配置 =========
k = 10  # 固定K
methods_rpt = ["1 RPT", "2 RPT", "4 RPT"]
methods_join = ["1 approx_join", "2 approx_join", "4 approx_join"]

# ========= 预处理函数 =========
def preprocess(df, method_list, k):
    """提取并修正 iteration=0 的 construct cost"""
    results = []
    for m in method_list:
        sub_all = df[(df["TopK"] == k) & (df["Method"] == m)].copy()
        if len(sub_all) == 0:
            continue

        # RPT 用 LeafSize 区分，JOIN 用 top_m 区分
        if "LeafSize" in sub_all.columns:
            group_key = "LeafSize"
        else:
            group_key = "top_m"

        for key, sub in sub_all.groupby(group_key):
            sub = sub.sort_values("NNDescent Iterations").copy()
            # 替换 iteration=0 的距离计算为 construct cost
            construct_col = (
                "Construction distance cost per point"
                if "Construction distance cost per point" in sub.columns
                else "Construction distance cost"
            )
            if construct_col in sub.columns:
                sub.loc[sub["NNDescent Iterations"] == 0, "Distance computation"] = sub.loc[
                    sub["NNDescent Iterations"] == 0, construct_col
                ]
            label_name = f"{m}, {group_key}={key}"
            results.append((label_name, sub))
    return results

rpt_results = preprocess(df_rpt, methods_rpt, k)
join_results = preprocess(df_join, methods_join, k)

# ========= 图 1：Iteration vs Recall =========
plt.figure(figsize=(8, 6))
plt.title(f"Recall@{k} vs Iteration", fontsize=14)
plt.xlabel("Iteration")
plt.ylabel("Recall@k")

for label, sub in rpt_results + join_results:
    plt.plot(
        sub["NNDescent Iterations"],
        sub["NNDescent Accuracy"],
        marker="o" if "JOIN" in label or "approx_join" in label else "s",
        linestyle="--" if "RPT" in label else "-",
        linewidth=2,
        label=label.replace("approx_join", "JOIN")
    )

plt.legend(fontsize=9)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(f"Glove_result_acc_iter_k{k}.png", dpi=300)
print(f"✅ Saved: Glove_result_acc_iter_k{k}.png")

# ========= 图 2：Iteration vs Distance computation =========
plt.figure(figsize=(8, 6))
plt.title(f"Distance Computation per Point vs Iteration (k={k})", fontsize=14)
plt.xlabel("Iteration")
plt.ylabel("Distance Computation per Point")

for label, sub in rpt_results + join_results:
    plt.plot(
        sub["NNDescent Iterations"],
        sub["Distance computation"],
        marker="o" if "JOIN" in label or "approx_join" in label else "s",
        linestyle="--" if "RPT" in label else "-",
        linewidth=2,
        label=label.replace("approx_join", "JOIN")
    )

plt.legend(fontsize=9)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(f"Glove_result_dist_iter_k{k}.png", dpi=300)
print(f"✅ Saved: Glove_result_dist_iter_k{k}.png")
