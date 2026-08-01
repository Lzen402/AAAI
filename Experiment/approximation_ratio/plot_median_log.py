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

    "lines.linewidth": 1.6,
    "lines.markersize": 6,
})


# ============================================================
# Load pkl
# ============================================================

def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# rpl = load_pkl("RPL_l2normalized.pkl")
# rpt = load_pkl("RPT_l2normalized.pkl")
# annoy = load_pkl("Annoy_l2normalized.pkl")
# random = load_pkl("Random_l2normalized.pkl")

# gt_similar = np.load(
#     "PATH_TO_DATA/codesearchnet_Cosine_k_100_distances.npy"
# )
gt_sim = np.load("PATH_TO_GT/word2vec_Cosine_k_100_indices.npy")
# remove self neighbour
rpl = load_pkl("RPL_l2normalized_word.pkl")
rpt = load_pkl("RPT_l2normalized_word.pkl")
annoy = load_pkl("Annoy_l2normalized_word.pkl")
random = load_pkl("Random_l2normalized_word.pkl")


gt_similar = gt_sim[:, :50]
gt_similar = np.clip(
    gt_similar,
    -1.0,
    1.0
)

gt_dist = np.sqrt(
    2 - 2 * gt_similar
)


print("L2 range:")
print(gt_dist.min())
print(gt_dist.max())
iterations = np.arange(7)



# ============================================================
# Compute median log approximation ratio
# ============================================================

def get_median_ratio(result):

    median_k1 = []
    median_k49 = []


    for t in iterations:

        approx_dist = result[t]["dist"]

        print("GT first:")
        print(gt_dist[0,:10])

        print("Approx first:")
        print(approx_dist[0,:10])
        print(
            "iteration",
            t,
            "shape",
            approx_dist.shape
        )



        # --------------------------------------------
        # approximation factor
        # --------------------------------------------

        with np.errstate(
                divide="ignore",
                invalid="ignore"
        ):

            ratio1 = (
                    approx_dist[:, 0]
                    /
                    gt_dist[:, 0]
            )


            ratio49 = (
                    approx_dist[:, 49]
                    /
                    gt_dist[:, 49]
            )


        # remove invalid
        ratio1 = ratio1[np.isfinite(ratio1)]
        ratio49 = ratio49[np.isfinite(ratio49)]


        # approximation factor should >= 1
        ratio1 = np.maximum(ratio1, 1.0)
        ratio49 = np.maximum(ratio49, 1.0)


        # IMPORTANT:
        # log(1)=0
        ratio1 = np.log(ratio1)
        ratio49 = np.log(ratio49)


        median_k1.append(
            np.median(ratio1)
        )

        median_k49.append(
            np.median(ratio49)
        )


    return median_k1, median_k49




rpl_k1, rpl_k49 = get_median_ratio(rpl)
rpt_k1, rpt_k49 = get_median_ratio(rpt)
annoy_k1, annoy_k49 = get_median_ratio(annoy)
random_k1, random_k49 = get_median_ratio(random)

print("\nResults:")
print("RPL k=1 :", rpl_k1)
print("RPT k=1 :", rpt_k1)
print("Random k=1 :", random_k1)

print("RPL k=49 :", rpl_k49)
print("RPT k=49 :", rpt_k49)
print("Random k=49 :", random_k49)



# ============================================================
# Plot
# ============================================================

COLOR_RPL = "#d62728"
COLOR_RPT = "#1f77b4"
COLOR_RANDOM = "#000000"
COLOR_ANNOY = "#2ca02c"

fig, axes = plt.subplots(
    1,
    2,
    figsize=(10, 3.8)
)



# ============================================================
# k=1
# ============================================================

ax = axes[0]


ax.plot(
    iterations,
    rpl_k1,
    color=COLOR_RPL,
    linestyle="-",
    marker="D",
    label="RPL"
)


ax.plot(
    iterations,
    rpt_k1,
    color=COLOR_RPT,
    linestyle="--",
    marker="s",
    label="RPT"
)


ax.plot(
    iterations,
    random_k1,
    color=COLOR_RANDOM,
    linestyle="-.",
    marker="^",
    label="Random Init"
)

ax.plot(
    iterations,
    annoy_k1,
    color=COLOR_ANNOY,
    linestyle=":",
    marker="o",
    label="ANNOY"
)

ax.set_title("$k=1$")


ax.set_xlabel(
    "NNDescent Iteration"
)


ax.set_ylabel(
    "Median log approximation ratio"
)


ax.set_xticks(iterations)


ax.grid(
    True,
    linestyle=":",
    alpha=0.6
)


# zero line
ax.axhline(
    y=0,
    linestyle=":",
    linewidth=1
)



# ============================================================
# k=50
# ============================================================

ax = axes[1]


ax.plot(
    iterations,
    rpl_k49,
    color=COLOR_RPL,
    linestyle="-",
    marker="D",
    label="RPL"
)


ax.plot(
    iterations,
    rpt_k49,
    color=COLOR_RPT,
    linestyle="--",
    marker="s",
    label="RPT"
)


ax.plot(
    iterations,
    random_k49,
    color=COLOR_RANDOM,
    linestyle="-.",
    marker="^",
    label="Random Init"
)

ax.plot(
    iterations,
    annoy_k49,
    color=COLOR_ANNOY,
    linestyle=":",
    marker="o",
    label="ANNOY"
)

ax.set_title("$k=50$")


ax.set_xlabel(
    "NNDescent Iteration"
)


ax.set_xticks(iterations)


ax.grid(
    True,
    linestyle=":",
    alpha=0.6
)


ax.axhline(
    y=0,
    linestyle=":",
    linewidth=1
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

handles = [handles[i] for i in order]
labels = [labels[i] for i in order]

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=False,
    bbox_to_anchor=(0.5, 1.08)
)


# ============================================================
# Layout
# ============================================================

fig.subplots_adjust(
    left=0.08,
    right=0.98,
    bottom=0.18,
    top=0.89,
    wspace=0.25
)



plt.savefig(
    "median_log_approximation_factor_l2_word.png",
    dpi=300,
    bbox_inches="tight"
)



plt.show()