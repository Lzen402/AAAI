import pandas as pd
import matplotlib.pyplot as plt

# ========= 基本配置 =========
CSV = "Sift1M_approx_join_test.csv"  # 你的 join 文件
TOPK = 50
ITER = 4

# ========= 读数 & 基本筛选 =========
df = pd.read_csv(CSV)

df = df[
    (df["TopK"] == TOPK) &
    (df["NNDescent Iterations"] == ITER) &
    (df["Method"].str.startswith("4 approx_join"))  # 你这批数据都是 4 approx_join
    ].copy()

# 为稳妥，转一下类型
for col in ["iProbe", "top_m", "Number of random vector"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(int)

# 给每条实验生成一个简明标签（图的 x 轴使用）
df["params"] = df.apply(
    lambda r: f"iP={r['iProbe']}, m={r['top_m']}, R={r['Number of random vector']}",
    axis=1
)

# --------- 帮助函数：按 R 分组，画“计算代价堆叠 + Accuracy” ---------
def plot_cost_by_R(group_df, R_value, save_prefix="Sift1M"):
    group_df = group_df.sort_values(["iProbe", "top_m"])
    x = range(len(group_df))
    bar_width = 0.55

    plt.figure(figsize=(9, 5))
    ax1 = plt.gca()

    # 堆叠柱：Construction distance cost per point + Distance computation
    ax1.bar(
        x, group_df["Construction distance cost per point"],
        width=bar_width, label="Construction cost per point"
    )
    ax1.bar(
        x, group_df["Distance computation"],
        bottom=group_df["Construction distance cost per point"],
        width=bar_width, label="Distance computation"
    )
    ax1.set_ylabel("Computation cost")
    ax1.set_xticks(x)
    ax1.set_xticklabels(group_df["params"], rotation=45, ha="right", fontsize=9)

    # Accuracy 右轴
    ax2 = ax1.twinx()
    ax2.plot(
        x, group_df["NNDescent Accuracy"],
        marker="o", linewidth=2, label="Accuracy"
    )
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1)

    # 标注数值
    for i, acc in enumerate(group_df["NNDescent Accuracy"]):
        ax2.text(i, acc + 0.02, f"{acc:.3f}", ha="center", va="bottom", fontsize=9)

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.title(f"Sift1M — Cost Stack + Acc (TopK={TOPK}, Iter={ITER}, R={R_value})")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_cost_R{R_value}.png", dpi=300, bbox_inches="tight")
    plt.show()

# --------- 帮助函数：按 R 分组，画“时间堆叠 + Accuracy” ---------
def plot_time_by_R(group_df, R_value, save_prefix="Sift1M"):
    group_df = group_df.sort_values(["iProbe", "top_m"])
    x = range(len(group_df))
    bar_width = 0.55

    plt.figure(figsize=(9, 5))
    ax1 = plt.gca()

    # 堆叠柱：Init Time + NNDescent Time
    ax1.bar(x, group_df["Init Time(ms)"], width=bar_width, label="Init Time")
    ax1.bar(
        x, group_df["NNDescent Time(ms)"],
        bottom=group_df["Init Time(ms)"],
        width=bar_width, label="NNDescent Time"
    )
    ax1.set_ylabel("Time (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(group_df["params"], rotation=45, ha="right", fontsize=9)

    # Accuracy 右轴
    ax2 = ax1.twinx()
    ax2.plot(
        x, group_df["NNDescent Accuracy"],
        marker="o", linewidth=2, label="Accuracy"
    )
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1)

    for i, acc in enumerate(group_df["NNDescent Accuracy"]):
        ax2.text(i, acc + 0.02, f"{acc:.3f}", ha="center", va="bottom", fontsize=9)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.title(f"Sift1M — Time Stack + Acc (TopK={TOPK}, Iter={ITER}, R={R_value})")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_time_R{R_value}.png", dpi=300, bbox_inches="tight")
    plt.show()

# --------- 帮助函数：散点图（效率-效果对比） ---------
def plot_scatter(df_in, x_col, title_suffix, save_name):
    # 颜色：按 top_m；marker：按 iProbe
    markers = {2: "o", 3: "s", 4: "D"}
    unique_topm = sorted(df_in["top_m"].unique())

    plt.figure(figsize=(8, 5))
    ax = plt.gca()

    for iProbe, sub in df_in.groupby("iProbe"):
        sub = sub.sort_values(x_col)
        # 用颜色循环映射 top_m
        for idx, tm in enumerate(unique_topm):
            part = sub[sub["top_m"] == tm]
            if part.empty:
                continue
            ax.scatter(
                part[x_col], part["NNDescent Accuracy"],
                marker=markers.get(iProbe, "o"),
                label=f"iP={iProbe}, m={tm}",
                s=60
            )
            # 轻量注记 R 值
            for _, r in part.iterrows():
                ax.text(r[x_col], r["NNDescent Accuracy"]+0.01, f"R={r['Number of random vector']}", fontsize=8, ha="center")

    ax.set_xlabel(x_col.replace("(ms)", " (ms)"))
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=2)
    plt.title(f"Sift1M — Acc vs {x_col} (TopK={TOPK}, Iter={ITER}) {title_suffix}")
    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches="tight")
    plt.show()

# ========= 1) / 2) 每个 R 单独出图（堆叠 + Accuracy） =========
for R in sorted(df["Number of random vector"].unique()):
    g = df[df["Number of random vector"] == R].copy()
    if g.empty:
        continue
    plot_cost_by_R(g, R, save_prefix="Sift1M_join")
    plot_time_by_R(g, R, save_prefix="Sift1M_join")

# ========= 3) 散点图（效率-效果） =========
# 3a) Accuracy vs Distance computation
plot_scatter(df, x_col="Distance computation",
             title_suffix="(colored by top_m, marker by iProbe)",
             save_name="Sift1M_join_acc_vs_dist.png")

# 3b) Accuracy vs NNDescent Time(ms)
plot_scatter(df, x_col="NNDescent Time(ms)",
             title_suffix="(colored by top_m, marker by iProbe)",
             save_name="Sift1M_join_acc_vs_time.png")
