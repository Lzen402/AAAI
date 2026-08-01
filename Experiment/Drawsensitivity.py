#### iprobe ######
import pandas as pd
import matplotlib.pyplot as plt
import os
#
# plt.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["Times New Roman", "Times"],
#     "mathtext.fontset": "stix",
#
#     "font.size": 8,
#     "axes.labelsize": 13,
#     "axes.titlesize": 13,
#     "xtick.labelsize": 12,
#     "ytick.labelsize": 12,
#     "legend.fontsize": 8,
#
#     "lines.linewidth": 1.6,
#     "lines.markersize": 5,
# })
#
# # ============================================================
# # 1. Load data
# # ============================================================
#
# csv_path = "landmark_result/Sensitivity/approx_join_k50_iprobe_seed100.csv"
# df = pd.read_csv(csv_path)
#
# df = df[
#     (df["Dataset"] == "landmark") &
#     (df["TopK"] == 50) &
#     (df["top_m"] == 25) &
#     (df["Method"].str.contains("approx_join"))
#     ].copy()
#
# # total distance = init + refinement
# df["TotalDistance"] = (
#         df["Construction distance cost per point"] +
#         df["Distance computation"]
# )
#
# iprobe_list = [1, 3, 5, 7, 9]
# xticks = [0, 2, 4, 6, 8, 10]
#
# # ============================================================
# # 2. Figure: 1 × 2 (Accuracy | Distance)
# # ============================================================
#
# fig, axes = plt.subplots(
#     1, 2,
#     figsize=(6.8, 2.6),
#     sharex=True
# )
#
# # ------------------------------------------------------------
# # (a) Accuracy
# # ------------------------------------------------------------
#
# ax = axes[0]
# for ip in iprobe_list:
#     sub = df[df["iProbe"] == ip].sort_values("NNDescent Iterations")
#     ax.plot(
#         sub["NNDescent Iterations"],
#         sub["NNDescent Accuracy"],
#         marker="o",
#         label=fr"$i={ip}$"
#     )
#
# ax.set_title("Accuracy")
# ax.set_xlabel("NNDescent Iteration")
# ax.set_ylabel("Recall@50", labelpad=4)
# ax.set_xticks(xticks)
# ax.grid(True, linestyle=":", alpha=0.6)
# ax.legend(frameon=False, ncol=2)
#
# # ------------------------------------------------------------
# # (b) Distance cost
# # ------------------------------------------------------------
#
# ax = axes[1]
# for ip in iprobe_list:
#     sub = df[df["iProbe"] == ip].sort_values("NNDescent Iterations")
#     ax.plot(
#         sub["NNDescent Iterations"],
#         sub["TotalDistance"],
#         marker="o",
#         label=fr"$i={ip}$"
#     )
#
# ax.set_title("Distance Cost")
# ax.set_xlabel("NNDescent Iteration")
# ax.set_ylabel("Avg #dist/point", labelpad=6)
# ax.set_xticks(xticks)
# ax.grid(True, linestyle=":", alpha=0.6)
# ax.legend(frameon=False, ncol=2)
#
# # ============================================================
# # 3. Layout
# # ============================================================
#
# plt.tight_layout(pad=0.6)
# plt.subplots_adjust(left=0.10, right=0.98)
#
# # ============================================================
# # 4. Save
# # ============================================================
#
# os.makedirs("landmark_result/Sensitivity", exist_ok=True)
# plt.savefig(
#     "landmark_result/Sensitivity/landmark_iprobe_sensitivity_k50_row.png",
#     dpi=300,
#     bbox_inches="tight"
# )
# plt.show()
#
# ####### m ###################
# import pandas as pd
# import matplotlib.pyplot as plt
# import os
#
# plt.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["Times New Roman", "Times"],
#     "mathtext.fontset": "stix",
#
#     "font.size": 8,
#     "axes.labelsize": 13,
#     "axes.titlesize": 13,
#     "xtick.labelsize": 12,
#     "ytick.labelsize": 12,
#     "legend.fontsize": 8,
#
#     "lines.linewidth": 1.6,
#     "lines.markersize": 5,
# })
#
# # ============================================================
# # 1. Load data
# # ============================================================
#
# csv_path = "landmark_result/Sensitivity/approx_join_k50_seed100.csv"
# df = pd.read_csv(csv_path)
#
# df = df[
#     (df["Dataset"] == "landmark") &
#     (df["TopK"] == 50) &
#     (df["Method"].str.contains("approx_join"))
#     ].copy()
#
# # total distance = init + refinement
# df["TotalDistance"] = (
#         df["Construction distance cost per point"] +
#         df["Distance computation"]
# )
#
# m_list = [5, 10, 20, 25, 50, 100]
# xticks = [0, 2, 4, 6, 8, 10]
#
# # ============================================================
# # 2. Figure: 1 × 2 (Accuracy | Distance)
# # ============================================================
#
# fig, axes = plt.subplots(
#     1, 2,
#     figsize=(6.8, 2.6),
#     sharex=True
# )
#
# # ------------------------------------------------------------
# # (a) Accuracy
# # ------------------------------------------------------------
#
# ax = axes[0]
# for m in m_list:
#     sub = df[df["top_m"] == m].sort_values("NNDescent Iterations")
#     ax.plot(
#         sub["NNDescent Iterations"],
#         sub["NNDescent Accuracy"],
#         marker="o",
#         label=fr"$m={m}$"
#     )
#
# ax.set_title("Accuracy")
# ax.set_xlabel("NNDescent Iteration")
# ax.set_ylabel("Recall@50", labelpad=4)
# ax.set_xticks(xticks)
# ax.grid(True, linestyle=":", alpha=0.6)
# ax.legend(frameon=False, ncol=2)
#
# # ------------------------------------------------------------
# # (b) Distance cost
# # ------------------------------------------------------------
#
# ax = axes[1]
# for m in m_list:
#     sub = df[df["top_m"] == m].sort_values("NNDescent Iterations")
#     ax.plot(
#         sub["NNDescent Iterations"],
#         sub["TotalDistance"],
#         marker="o",
#         label=fr"$m={m}$"
#     )
#
# ax.set_title("Distance Cost")
# ax.set_xlabel("NNDescent Iteration")
# ax.set_ylabel("Avg #dist/point", labelpad=6)
# ax.set_xticks(xticks)
# ax.grid(True, linestyle=":", alpha=0.6)
# ax.legend(frameon=False, ncol=2)
#
# # ============================================================
# # 3. Layout
# # ============================================================
#
# plt.tight_layout(pad=0.6)
# plt.subplots_adjust(left=0.10, right=0.98)
#
# # ============================================================
# # 4. Save
# # ============================================================
#
# os.makedirs("landmark_result/Sensitivity", exist_ok=True)
# plt.savefig(
#     "landmark_result/Sensitivity/landmark_m_sensitivity_k50_row.png",
#     dpi=300,
#     bbox_inches="tight"
# )
# plt.show()

#
#
#
#
#
#
#
#
# import pandas as pd
# import matplotlib.pyplot as plt
# import os
# import re
#
# plt.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["Times New Roman", "Times"],
#     "mathtext.fontset": "stix",
#
#     "font.size": 8,
#     "axes.labelsize": 13,
#     "axes.titlesize": 13,
#     "xtick.labelsize": 12,
#     "ytick.labelsize": 12,
#     "legend.fontsize": 8,
#
#     "lines.linewidth": 1.6,
#     "lines.markersize": 5,
# })
#
# topk = 20
# m_value = 25
# dataset_name = "landmark"
#
# # ============================================================
# # 1. Load data
# # ============================================================
#
# csv_path = f"{dataset_name}_result/Sensitivity/approx_join_k{topk}_nrepeat_seed100.csv"
# df = pd.read_csv(csv_path)
#
# # ---- 解析 repeat（1 / 4 / 8 / 12 / 16）----
# def parse_repeat(s):
#     m = re.match(r"\s*(\d+)\s+approx_join", str(s))
#     return int(m.group(1)) if m else None
#
# df["repeat"] = df["Method"].apply(parse_repeat)
#
# # ---- 固定条件：dataset / k / m / approx_join ----
# df = df[
#     (df["Dataset"] == dataset_name) &
#     (df["TopK"] == topk) &
#     (df["top_m"] == m_value) &
#     (df["repeat"].isin([1, 4, 8, 12, 16]))
#     ].copy()
#
# # total distance = init + refinement
# df["TotalDistance"] = (
#         df["Construction distance cost per point"] +
#         df["Distance computation"]
# )
#
# # ============================================================
# # 2. Figure: 1 × 2 (Accuracy | Distance)
# # ============================================================
#
# fig, axes = plt.subplots(
#     1, 2,
#     figsize=(6.8, 2.6),
#     sharex=True
# )
#
# repeat_list = [1, 4, 8, 12, 16]
# xticks = [0, 2, 4, 6, 8, 10]
#
# # ------------------------------------------------------------
# # (a) Accuracy
# # ------------------------------------------------------------
#
# ax = axes[0]
# for r in repeat_list:
#     sub = df[df["repeat"] == r].sort_values("NNDescent Iterations")
#     label = "1 Table" if r == 1 else f"{r} Tables"
#
#     ax.plot(
#         sub["NNDescent Iterations"],
#         sub["NNDescent Accuracy"],
#         marker="o",
#         label=label
#     )
#
# ax.set_title("Accuracy")
# ax.set_xlabel("NNDescent Iteration")
# ax.set_ylabel(f"Recall@{topk}", labelpad=4)
# ax.set_xticks(xticks)
# ax.grid(True, linestyle=":", alpha=0.6)
# ax.legend(frameon=False, ncol=2)
#
# # ------------------------------------------------------------
# # (b) Distance cost
# # ------------------------------------------------------------
#
# ax = axes[1]
# for r in repeat_list:
#     sub = df[df["repeat"] == r].sort_values("NNDescent Iterations")
#     label = "1 Table" if r == 1 else f"{r} Tables"
#
#     ax.plot(
#         sub["NNDescent Iterations"],
#         sub["TotalDistance"],
#         marker="o",
#         label=label
#     )
#
# ax.set_title("Distance Cost")
# ax.set_xlabel("NNDescent Iteration")
# ax.set_ylabel("Avg #dist/point", labelpad=6)
# ax.set_xticks(xticks)
# ax.grid(True, linestyle=":", alpha=0.6)
# ax.legend(frameon=False, ncol=2)
#
# # ============================================================
# # 3. Layout
# # ============================================================
#
# plt.tight_layout(pad=0.6)
# plt.subplots_adjust(left=0.10, right=0.98)
#
# # ============================================================
# # 4. Save
# # ============================================================
#
# out_dir = f"{dataset_name}_result/Sensitivity"
# os.makedirs(out_dir, exist_ok=True)
#
# plt.savefig(
#     f"{out_dir}/{dataset_name}_repeat_sensitivity_k{topk}_m{m_value}.png",
#     dpi=300,
#     bbox_inches="tight"
# )
# plt.show()


############### D ##################
#### D sensitivity (fixed iProbe = 3) ######
############### D sensitivity (robust version) ################
import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================================
# 0. Plot style (保持你原来的 ICML 风格)
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix",

    "font.size": 8,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,

    "lines.linewidth": 1.6,
    "lines.markersize": 5,
})

# ============================================================
# 1. Load CSV
# ============================================================

csv_path = "landmark_result/Sensitivity/approx_join_k20_D_sweep_seed100.csv"
df = pd.read_csv(csv_path)

# ============================================================
# 2. 强制清洗（这是你之前出问题的根源）
# ============================================================

# 去掉字符串列的隐藏空格
df["Method"] = df["Method"].astype(str).str.strip()
df["Dataset"] = df["Dataset"].astype(str).str.strip()

# 强制数值列类型统一
for col in ["TopK", "iProbe", "top_m", "Number of random vector"]:
    df[col] = df[col].astype(int)

# ============================================================
# 3. 严格筛选：你“明确说要的条件”
# ============================================================

df = df[
    (df["Dataset"] == "landmark") &
    (df["Method"] == "4 approx_join") &
    (df["TopK"] == 20) &
    (df["iProbe"] == 3) &
    (df["top_m"] == 25)
    ].copy()

# 👉 保险检查：没有 3 个 D 直接报错
present_D = sorted(df["Number of random vector"].unique())
print("Present D:", present_D)
assert present_D == [256, 512, 1024], \
    f"D mismatch! Expect [256,512,1024], got {present_D}"

# ============================================================
# 4. Total distance
# ============================================================

df["TotalDistance"] = (
        df["Construction distance cost per point"] +
        df["Distance computation"]
)

# ============================================================
# 5. Plot config
# ============================================================

D_list = [256, 512, 1024]
xticks = [0, 2, 4, 6, 8, 10]

linestyle_map = {
    256: "-",
    512: "-",
    1024: "-"
}

# ============================================================
# 6. Figure: 1 × 2 (Accuracy | Distance)
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.8, 2.6),
    sharex=True
)

# ------------------------------------------------------------
# (a) Accuracy
# ------------------------------------------------------------

ax = axes[0]
for D in D_list:
    sub = df[df["Number of random vector"] == D] \
        .sort_values("NNDescent Iterations")

    ax.plot(
        sub["NNDescent Iterations"],
        sub["NNDescent Accuracy"],
        marker="o",
        linestyle=linestyle_map[D],
        label=fr"$D'={D}$"
    )

ax.set_title("Accuracy")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel("Recall@20", labelpad=4)
ax.set_xticks(xticks)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(frameon=False)

# ------------------------------------------------------------
# (b) Distance cost
# ------------------------------------------------------------

ax = axes[1]
for D in D_list:
    sub = df[df["Number of random vector"] == D] \
        .sort_values("NNDescent Iterations")

    ax.plot(
        sub["NNDescent Iterations"],
        sub["TotalDistance"],
        marker="o",
        linestyle=linestyle_map[D],
        label=fr"$D'={D}$"
    )

ax.set_title("Distance Cost")
ax.set_xlabel("NNDescent Iteration")
ax.set_ylabel("Avg #dist/point", labelpad=6)
ax.set_xticks(xticks)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(frameon=False)

# ============================================================
# 7. Layout & save
# ============================================================

plt.tight_layout(pad=0.6)
plt.subplots_adjust(left=0.10, right=0.98)

os.makedirs("landmark_result/Sensitivity", exist_ok=True)
plt.savefig(
    "landmark_result/Sensitivity/landmark_D_sensitivity_k20_row.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
