import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================================
# 1. Config
# ============================================================

dataset = "landmark"
topk = 20
m_value = 25
REP = 4   # 只画 4 的

BASE_JOIN = f"{dataset}_result"
BASE_SAVE = "mainresults"
os.makedirs(BASE_SAVE, exist_ok=True)

# ============================================================
# 2. Style（保持你论文风格）
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix",

    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,

    "lines.linewidth": 2,
    "lines.markersize": 6,
})

# 颜色（按你要求）
COLOR_JOIN = "#d62728"   # 红色
COLOR_KNN  = "#1f77b4"   # 蓝色

XTICKS = [0, 2, 4, 6, 8, 10]

# ============================================================
# 3. Load CSV
# ============================================================

df_join = pd.read_csv(
    f"{BASE_JOIN}/approx_join_centering/approx_join_seed82.csv"
)

df_knn = pd.read_csv(
    f"{BASE_JOIN}/landmark_approx_kNN_results1.csv"
)

# ============================================================
# 4. Filter data
# ============================================================

# -------- 4 approx_join --------
sub_join = df_join[
    (df_join["Method"].str.lower() == f"{REP} approx_join") &
    (df_join["TopK"] == topk) &
    (df_join["top_m"] == m_value)
    ].copy()

assert not sub_join.empty, "❌ No data for 4 approx_join"

sub_join["TotalDistance"] = (
        sub_join["Distance computation"] +
        sub_join["Construction distance cost per point"]
)

# -------- 4 approx_knn --------
sub_knn = df_knn[
    (df_knn["Method"].str.lower() == f"{REP} approx_knn") &
    (df_knn["TopK"] == topk) &
    (df_knn["top_m"] == m_value)
    ].copy()

assert not sub_knn.empty, "❌ No data for 4 approx_knn"

sub_knn["TotalDistance"] = (
        sub_knn["Distance computation"] +
        sub_knn["Construction distance cost per point"]
)

# ============================================================
# 5. Plot: ONE figure (Recall | Distance)
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharex=True)

# ------------------------------------------------------------
# (a) Recall — 左边
# ------------------------------------------------------------

ax = axes[0]

ax.plot(
    sub_join["NNDescent Iterations"],
    sub_join["NNDescent Accuracy"],
    color=COLOR_JOIN,
    marker="o",
    label="RPL"
)

ax.plot(
    sub_knn["NNDescent Iterations"],
    sub_knn["NNDescent Accuracy"],
    color=COLOR_KNN,
    marker="s",
    label="LSH"
)

ax.set_title("Accuracy")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel(f"Recall@{topk}")
ax.set_xticks(XTICKS)
ax.grid(True, linestyle=":", alpha=0.7)
ax.legend(frameon=False)

# ------------------------------------------------------------
# (b) Distance — 右边
# ------------------------------------------------------------

ax = axes[1]

ax.plot(
    sub_join["NNDescent Iterations"],
    sub_join["TotalDistance"],
    color=COLOR_JOIN,
    marker="o",
    label="RPL"
)

ax.plot(
    sub_knn["NNDescent Iterations"],
    sub_knn["TotalDistance"],
    color=COLOR_KNN,
    marker="s",
    label="LSH"
)

ax.set_title("Distance Cost")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel("Avg #dist/point")
ax.set_xticks(XTICKS)
ax.grid(True, linestyle=":", alpha=0.7)
ax.legend(frameon=False)

# ============================================================
# 6. Layout + Save
# ============================================================

plt.tight_layout(pad=0.8)

plt.savefig(
    f"{BASE_SAVE}/{dataset}_4join_4approxknn_combined.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
