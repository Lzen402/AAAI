import pickle
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Style
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix",

    "font.size": 16,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,

    "lines.linewidth": 1.8,
    "lines.markersize": 7,
})

# ============================================================
# Load
# ============================================================

def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)

# rpl = load_pkl("RPL_l2normalized.pkl")
# rpt = load_pkl("RPT_l2normalized.pkl")
# annoy = load_pkl("Annoy_l2normalized.pkl")
# random = load_pkl("Random_l2normalized.pkl")
# gt_sim = np.load("PATH_TO_DATA/codesearchnet_Cosine_k_100_distances.npy")


gt_sim = np.load("PATH_TO_DATA/word2vec_Cosine_k_100_distances.npy")
rpl = load_pkl("RPL_cosine_word.pkl")
rpt = load_pkl("RPT_l2normalized_word.pkl")
annoy = load_pkl("Annoy_l2normalized_word.pkl")
random = load_pkl("Random_l2normalized_word.pkl")

gt_sim = gt_sim[:,:50]

# numerical precision
gt_sim = np.clip(
    gt_sim,
    -1.0,
    1.0
)

# cosine similarity -> L2 distance
gt_dist = np.sqrt(
    2 - 2 * gt_sim
)

print("GT L2 range:")
print(gt_dist.min())
print(gt_dist.max())

# ============================================================
# Figure setting
# ============================================================

iter0 = 0
iter_new = 2
k_=1
c_values_iter0 = np.linspace(
    1.0,
    2.1,
    10
)

c_values_iter4 = np.linspace(
    1.0,
    1.1,
    10
)

# ============================================================
# Coverage
# ============================================================

def compute_coverage(result,
                     iteration,
                     c_values,
                     k_index=0):

    approx_dist = result[iteration]["dist"]

    ratio = (
            approx_dist[:,k_index]
            /
            gt_dist[:,k_index]
    )

    ratio = (ratio[np.isfinite(ratio)])

    # ratio = np.maximum(
    #     ratio,
    #     1.0
    # )

    coverage = []

    print("--------------------------------")
    print("Iteration:", iteration)

    for c in c_values:

        percent = (
                np.mean(
                    ratio <= c
                )
                * 100
        )

        coverage.append(percent)

        print(
            f"c={c:.2f}  coverage={percent:.2f}%"
        )

    return coverage

# ============================================================
# Compute coverage
# ============================================================

# iteration 0
rpl_iter0 = compute_coverage(
    rpl,
    iter0,
    c_values_iter0,
    k_index=k_
)

rpt_iter0 = compute_coverage(
    rpt,
    iter0,
    c_values_iter0,
    k_index=k_
)

annoy_iter0 = compute_coverage(
    annoy,
    iter0,
    c_values_iter0,
    k_index=k_
)

random_iter0 = compute_coverage(
    random,
    iter0,
    c_values_iter0,
    k_index=k_
)


# iteration 4
rpl_iter4 = compute_coverage(
    rpl,
    iter_new,
    c_values_iter4,
    k_index=k_
)

rpt_iter4 = compute_coverage(
    rpt,
    iter_new,
    c_values_iter4,
    k_index=k_
)

annoy_iter4 = compute_coverage(
    annoy,
    iter_new,
    c_values_iter4,
    k_index=k_
)

random_iter4 = compute_coverage(
    random,
    iter_new,
    c_values_iter4,
    k_index=k_
)


# ============================================================
# Plot
# ============================================================

COLOR_RPL = "#d62728"
COLOR_RPT = "#1f77b4"
COLOR_ANNOY = "#2ca02c"
COLOR_RANDOM = "#000000"


fig, axes = plt.subplots(
    1,
    2,
    figsize=(10,4)
)


# ============================================================
# Iteration 0
# ============================================================

ax = axes[0]


ax.plot(
    c_values_iter0,
    rpl_iter0,
    color=COLOR_RPL,
    marker="D",
    linestyle="-",
    label="RPL"
)

ax.plot(
    c_values_iter0,
    rpt_iter0,
    color=COLOR_RPT,
    marker="s",
    linestyle="--",
    label="RPT"
)

ax.plot(
    c_values_iter0,
    annoy_iter0,
    color=COLOR_ANNOY,
    marker="o",
    linestyle=":",
    label="ANNOY"
)

ax.plot(
    c_values_iter0,
    random_iter0,
    color=COLOR_RANDOM,
    marker="^",
    linestyle="-.",
    label="Random Init"
)


ax.set_title(
    f"NNDescent Iteration = {iter0}"
)

ax.set_xlabel(
    r"$c$"
)

ax.set_ylabel(
    "Coverage (%)"
)


ax.set_xticks(
    np.arange(1.0, 2.25, 0.25)
)
ax.set_ylim(
    0,
    105
)

ax.grid(
    True,
    linestyle=":",
    alpha=0.6
)



# ============================================================
# Iteration 4
# ============================================================

ax = axes[1]


ax.plot(
    c_values_iter4,
    rpl_iter4,
    color=COLOR_RPL,
    marker="D",
    linestyle="-",
    label="RPL"
)

ax.plot(
    c_values_iter4,
    rpt_iter4,
    color=COLOR_RPT,
    marker="s",
    linestyle="--",
    label="RPT"
)

ax.plot(
    c_values_iter4,
    annoy_iter4,
    color=COLOR_ANNOY,
    marker="o",
    linestyle=":",
    label="ANNOY"
)

ax.plot(
    c_values_iter4,
    random_iter4,
    color=COLOR_RANDOM,
    marker="^",
    linestyle="-.",
    label="Random Init"
)


ax.set_title(
    f"NNDescent Iteration = {iter_new}"
)

ax.set_xlabel(
    r"$c$"
)

ax.set_xticks(
    [1.0,1.02,1.04,1.06,1.08,1.10]
)
# ax.set_xticks(
#     np.arange(1.0, 1.1, 0.25)
# )
ax.set_ylim(
    0,
    105
)

ax.grid(
    True,
    linestyle=":",
    alpha=0.6
)


# ============================================================
# Legend
# ============================================================

handles, labels = axes[1].get_legend_handles_labels()

order = [
    labels.index("RPL"),
    labels.index("RPT"),
    labels.index("ANNOY"),
    labels.index("Random Init")
]


handles = [
    handles[i]
    for i in order
]

labels = [
    labels[i]
    for i in order
]


fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=False,
    bbox_to_anchor=(0.5,1.05)
)


# ============================================================
# Layout
# ============================================================

fig.subplots_adjust(
    left=0.10,
    right=0.98,
    bottom=0.18,
    top=0.82,
    wspace=0.28
)


plt.savefig(
    "coverage_curve_l2_word.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()