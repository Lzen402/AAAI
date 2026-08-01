import pandas as pd
import matplotlib.pyplot as plt

# ========= 读取 CSV =========
rpt_path = "RPT.csv"
approx_path = "Sift1M_approx_join.csv"

df_rpt = pd.read_csv(rpt_path)
df_approx = pd.read_csv(approx_path)

# ========= 配置要对比的参数组合 =========
# RPT：Method + LeafSize

rpt_configs = [
    ("4 RPT", 100),
    ("2 RPT", 100),
    ("1 RPT", 100),
]

# approx_join：Method + top_m
approx_configs = [
    ("4 approx_join", 100),
    ("2 approx_join", 100),
    ("1 approx_join", 100),
]

# ========= 图1：Distance computation =========
plt.figure(figsize=(8, 6))
for method, leaf_size in rpt_configs:
    sub = df_rpt[
        (df_rpt["Method"] == method) &
        (df_rpt["LeafSize"] == leaf_size)
        ].sort_values("NNDescent Iterations")
    if sub.empty:
        continue
    plt.plot(
        sub["NNDescent Iterations"],
        sub["Distance computation"],
        marker="o",
        linestyle="-",
        label=f"{method}, leaf={leaf_size}"
    )

for method, top_m in approx_configs:
    sub = df_approx[
        (df_approx["iProbe"] == 3) &
        (df_approx["Method"] == method) &
        (df_approx["top_m"] == top_m)
        ].sort_values("NNDescent Iterations")
    if sub.empty:
        continue
    plt.plot(
        sub["NNDescent Iterations"],
        sub["Distance computation"],
        marker="s",
        linestyle="--",
        label=f"{method}, top_m={top_m}"
    )

plt.xlabel("NNDescent Iterations")
plt.ylabel("Distance computation")
plt.title("SIFT1M: Distance Computation Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("sift1m_distance.png", dpi=300, bbox_inches="tight")
plt.show()

# ========= 图2：Accuracy =========
plt.figure(figsize=(8, 6))
for method, leaf_size in rpt_configs:
    sub = df_rpt[
        (df_rpt["Method"] == method) &
        (df_rpt["LeafSize"] == leaf_size)
        ].sort_values("NNDescent Iterations")
    if sub.empty:
        continue
    plt.plot(
        sub["NNDescent Iterations"],
        sub["NNDescent Accuracy"],
        marker="o",
        linestyle="-",
        label=f"{method}, leaf={leaf_size}"
    )

for method, top_m in approx_configs:
    sub = df_approx[
        (df_approx["Method"] == method) &
        (df_approx["top_m"] == top_m)
        ].sort_values("NNDescent Iterations")
    if sub.empty:
        continue
    plt.plot(
        sub["NNDescent Iterations"],
        sub["NNDescent Accuracy"],
        marker="s",
        linestyle="--",
        label=f"{method}, top_m={top_m}"
    )

plt.xlabel("NNDescent Iterations")
plt.ylabel("Accuracy")
plt.title("SIFT1M: NNDescent Accuracy Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("sift_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()
