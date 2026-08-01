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
    "legend.fontsize": 13,

    "lines.linewidth": 1.8,
    "lines.markersize": 7,
})


# ============================================================
# Load
# ============================================================

def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


rpl = load_pkl("RPL_l2.pkl")
rpt = load_pkl("RPT_l2.pkl")
annoy = load_pkl("Annoy_l2.pkl")
random = load_pkl("Random_l2.pkl")


# ============================================================
# Ground Truth
# ============================================================

gt_similar = np.load(
    "PATH_TO_DATA/codesearchnet_L2_k_100_distances.npy"
)


gt_similar = gt_similar[:, 1:51]
gt_similar = np.clip(
    gt_similar,
    -1.0,
    1.0
)

gt_dist = np.sqrt(
    2 - 2 * gt_similar
)

print("GT shape:", gt_dist.shape)

it1=0
it2=4
# ============================================================
# Coverage computation
# ============================================================

c_values_iter0 = np.arange(1.0, 3.1, 0.2)

c_values_iter2 = np.arange(1.0, 1.7, 0.1)



def compute_coverage(result, iteration, c_values):

    approx_dist = result[iteration]["dist"]

    print(
        "Iteration:",
        iteration,
        "shape:",
        approx_dist.shape
    )


    # 1NN approximation ratio

    ratio = (
            approx_dist[:, 1]
            /
            gt_dist[:, 1]
    )


    ratio = ratio[np.isfinite(ratio)]


    # approximation factor >= 1

    ratio = np.maximum(
        ratio,
        1.0
    )


    coverage = []


    print("----------------------------")

    for c in c_values:

        percent = np.mean(
            ratio < c
        ) * 100

        coverage.append(percent)

        print(
            f"c={c:.1f}, coverage={percent:.2f}%"
        )


    print()

    return coverage



# ============================================================
# Compute
# ============================================================

# iteration 0

rpl_iter0 = compute_coverage(
    rpl,
    it1,
    c_values_iter0
)

rpt_iter0 = compute_coverage(
    rpt,
    it1,
    c_values_iter0
)

annoy_iter0 = compute_coverage(
    annoy,
    it1,
    c_values_iter0
)

random_iter0 = compute_coverage(
    random,
    it1,
    c_values_iter0
)



# iteration 2

rpl_iter2 = compute_coverage(
    rpl,
    it2,
    c_values_iter2
)

rpt_iter2 = compute_coverage(
    rpt,
    it2,
    c_values_iter2
)

annoy_iter2 = compute_coverage(
    annoy,
    it2,
    c_values_iter2
)

random_iter2 = compute_coverage(
    random,
    it2,
    c_values_iter2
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
    "NNDescent Iteration = 0"
)

ax.set_xlabel(
    r"$c$"
)

ax.set_ylabel(
    "Coverage (%)"
)


ax.set_xticks(
    c_values_iter0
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
# Iteration 2
# ============================================================

ax = axes[1]


ax.plot(
    c_values_iter2,
    rpl_iter2,
    color=COLOR_RPL,
    marker="D",
    linestyle="-",
    label="RPL"
)


ax.plot(
    c_values_iter2,
    rpt_iter2,
    color=COLOR_RPT,
    marker="s",
    linestyle="--",
    label="RPT"
)


ax.plot(
    c_values_iter2,
    annoy_iter2,
    color=COLOR_ANNOY,
    marker="o",
    linestyle=":",
    label="ANNOY"
)


ax.plot(
    c_values_iter2,
    random_iter2,
    color=COLOR_RANDOM,
    marker="^",
    linestyle="-.",
    label="Random Init"
)


ax.set_title(
    "NNDescent Iteration = 2"
)


ax.set_xlabel(
    r"$c$"
)


ax.set_xticks(
    c_values_iter2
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
    "coverage_curve_l2.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()