import pandas as pd
import matplotlib.pyplot as plt

# === 文件路径 ===
df_join = pd.read_csv("Sift1M_approx_join.csv")
df_rpt = pd.read_csv("RPT.csv")

# === 筛选 TopK = 20 ===
df_join = df_join[df_join["TopK"] == 50]
df_rpt = df_rpt[df_rpt["TopK"] == 50]

# === 颜色映射：Method 相同颜色 ===
method_colors = {
    1: "tab:blue",
    2: "tab:orange",
    4: "tab:green"
}

# === 公共绘图函数 ===
def plot_join_vs_rpt(iProbe_value):
    plt.figure(figsize=(8, 6))

    # --- Join ---
    df_sub_join = df_join[df_join["iProbe"] == iProbe_value]
    for method, sub_df in df_sub_join.groupby("Method"):
        method_num = int(str(method).split()[0])  # 从 "1 approx_join" 提取数字 1
        color = method_colors.get(method_num, "gray")
        sub_df = sub_df.sort_values("Distance computation")
        plt.plot(
            sub_df["Distance computation"],
            sub_df["NNDescent Time(ms)"],
            marker="o",
            linestyle='-',
            color=color,
            label=f"{method_num} ApproxJoin"
        )

    # --- RPT ---
    for method_num, sub_df in df_rpt.groupby(df_rpt["Method"].str.extract(r"(\d+)")[0].astype(int)):
        color = method_colors.get(method_num, "gray")
        sub_df = sub_df.sort_values("Distance computation")
        plt.plot(
            sub_df["Distance computation"],
            sub_df["NNDescent Time(ms)"],
            marker="s",
            linestyle='--',
            color=color,
            label=f"{method_num} RPT"
        )

    # --- 样式 ---
    plt.xlabel("Distance computation")
    plt.ylabel("NNDescent Time (ms)")
    plt.title(f"NNDescent Time vs Distance computation (TopK=20, iProbe={iProbe_value})")
    plt.legend(fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"Sift_time_vs_distance_iProbe{iProbe_value}.png", dpi=300, bbox_inches="tight")
    plt.show()


# === 分别绘制两张图 ===
plot_join_vs_rpt(3)

