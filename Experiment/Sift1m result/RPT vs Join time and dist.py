import pandas as pd
import matplotlib.pyplot as plt

# ========= 配置 =========
iteration_to_select = 4
topk = 50

# ========= 读取 CSV =========
df_join = pd.read_csv("Sift1M_approx_join.csv")
df_rpt = pd.read_csv("RPT.csv")

# ========= 筛选 TopK、Iter、iProbe =========
df_join = df_join[
    (df_join["TopK"] == topk) &
    (df_join["NNDescent Iterations"] == iteration_to_select) &
    (df_join["iProbe"] == 3) &
    (df_join["top_m"].isin([100]))
    # (df_join["qProbe"] == 1) &
    # (df_join["distance"] == "Cosine") &
    # (df_join["centering"] == True)
    ]


df_rpt = df_rpt[
    (df_rpt["TopK"] == topk) &
    (df_rpt["NNDescent Iterations"] == iteration_to_select) &
    (
            ((df_rpt["Method"] == "1 RPT") & (df_rpt["LeafSize"] == 100)) |
            ((df_rpt["Method"] == "2 RPT") & (df_rpt["LeafSize"] == 100)) |
            ((df_rpt["Method"] == "4 RPT") & (df_rpt["LeafSize"] == 100))
    )
    ]

# ========= 提取方法编号 =========
df_join["method_num"] = df_join["Method"].apply(lambda x: int(str(x).split()[0]))
df_rpt["method_num"] = df_rpt["Method"].apply(lambda x: int(str(x).split()[0]))

# ========= 合并 Join 与 RPT =========
df_all = []
for m in sorted(df_join["method_num"].unique()):
    join_row = df_join[df_join["method_num"] == m].iloc[0]
    rpt_row = df_rpt[df_rpt["method_num"] == m].iloc[0] if m in df_rpt["method_num"].values else None
    df_all.append({
        "Method": f"{m} Join",
        "Construction": join_row["Construction distance cost per point"],
        "Computation": join_row["Distance computation"],
        "Accuracy": join_row["NNDescent Accuracy"]
    })
    if rpt_row is not None:
        df_all.append({
            "Method": f"{m} RPT",
            "Construction": rpt_row["Construction distance cost"],
            "Computation": rpt_row["Distance computation"],
            "Accuracy": rpt_row["NNDescent Accuracy"]
        })
df_all = pd.DataFrame(df_all)
print(df_all)

# ========= 图 1：堆叠柱状图 + Accuracy =========
plt.figure(figsize=(8, 5))
bar_width = 0.5
x = range(len(df_all))

ax1 = plt.gca()
ax1.bar(
    x,
    df_all["Construction"],
    width=bar_width,
    label="Construction cost",
    color="C0"
)
ax1.bar(
    x,
    df_all["Computation"],
    bottom=df_all["Construction"],
    width=bar_width,
    label="Distance computation",
    color="C1"
)
ax1.set_ylabel("Cost")
ax1.set_xticks(x)
ax1.set_xticklabels(df_all["Method"], rotation=45, ha="right", fontsize=10)

# ===== Accuracy 折线图 =====
ax2 = ax1.twinx()
ax2.plot(x, df_all["Accuracy"], color="red", marker="o", linewidth=2, label="Accuracy")
ax2.set_ylabel("Accuracy")
ax2.set_ylim(0, 1)

# ===== 在折线上标注 Accuracy =====
for i, acc in enumerate(df_all["Accuracy"]):
    ax2.text(i, acc + 0.02, f"{acc:.3f}", ha='center', va='bottom', color='red', fontsize=9)

# ===== 合并图例 =====
lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines + lines2, labels + labels2, loc="upper left")

plt.title(f"Sift1M K={topk}, Iter={iteration_to_select} (iProbe=3) — Join vs RPT (Cost)")
plt.tight_layout()
plt.savefig(f"Sift1M_join_rpt_cost_iProbe3_iter{iteration_to_select}.png", dpi=300, bbox_inches="tight")
plt.show()

# ========= 图 2：时间堆叠 + Accuracy =========
plt.figure(figsize=(10, 5))
bar_width = 0.5

df_time = []
for m in sorted(df_join["method_num"].unique()):
    join_row = df_join[df_join["method_num"] == m].iloc[0]
    rpt_row = df_rpt[df_rpt["method_num"] == m].iloc[0] if m in df_rpt["method_num"].values else None
    df_time.append({
        "Method": f"{m} Join",
        "Init": join_row["Init Time(ms)"],
        "NNDescent": join_row["NNDescent Time(ms)"],
        "Accuracy": join_row["NNDescent Accuracy"]
    })
    if rpt_row is not None:
        df_time.append({
            "Method": f"{m} RPT",
            "Init": rpt_row["Init Time(ms)"],
            "NNDescent": rpt_row["NNDescent Time(ms)"],
            "Accuracy": rpt_row["NNDescent Accuracy"]
        })
df_time = pd.DataFrame(df_time)

x = range(len(df_time))
ax1 = plt.gca()
ax1.bar(x, df_time["Init"], width=bar_width, label="Init Time", color="C0")
ax1.bar(x, df_time["NNDescent"], bottom=df_time["Init"], width=bar_width, label="NNDescent Time", color="C1")
ax1.set_ylabel("Time (ms)")
ax1.set_xticks(x)
ax1.set_xticklabels(df_time["Method"], rotation=45, ha="right", fontsize=10)

# ===== Accuracy 折线 =====
ax2 = ax1.twinx()
ax2.plot(x, df_time["Accuracy"], color="red", marker="o", linewidth=2, label="Accuracy")
ax2.set_ylabel("Accuracy")
ax2.set_ylim(0, 1)

# ===== 标注 Accuracy =====
for i, acc in enumerate(df_time["Accuracy"]):
    ax2.text(i, acc + 0.02, f"{acc:.3f}", ha='center', va='bottom', color='red', fontsize=9)

# ===== 合并图例 =====
lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines + lines2, labels + labels2, loc="upper left")

plt.title(f"Sift1M K={topk}, Iter={iteration_to_select} (iProbe=3) — Join vs RPT (Time)")
plt.tight_layout()
plt.savefig(f"Sift1M_join_rpt_time_iProbe3_iter{iteration_to_select}.png", dpi=300, bbox_inches="tight")
plt.show()
