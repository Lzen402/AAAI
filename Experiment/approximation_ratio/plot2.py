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
# Load
# ============================================================

def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


rpl = load_pkl("RPL.pkl")
rpt = load_pkl("RPT.pkl")
random_init = load_pkl("Random.pkl")


# ============================================================
# Ground truth
# ============================================================

gt_similarity = np.load(
    "PATH_TO_DATA/codesearchnet_Cosine_k_100_distances.npy"
)

gt_dist = 1 - gt_similarity

# remove self
gt_dist = gt_dist[:, 1:]


iterations = np.arange(7)


# ============================================================
# Compute percentage with approximation factor <= c0
# ============================================================

def get_percentage(result, c0=1.5):

    percentages = []

    for t in iterations:

        approx_dist = result[t]["dist"]

        # remove self
        if approx_dist.shape[1] == 50:
            approx_dist = approx_dist[:, 1:]


        ratio = (
                approx_dist[:, 0]
                /
                gt_dist[:, 0]
        )


        ratio = ratio[np.isfinite(ratio)]

        ratio = np.maximum(ratio, 1.0)


        percentage = (
                np.mean(ratio <= c0)
                * 100
        )

        percentages.append(percentage)


    return percentages



c0 = 1.1

rpl_percentage = get_percentage(rpl, c0)
rpt_percentage = get_percentage(rpt, c0)
random_percentage = get_percentage(random_init, c0)



print("RPL:", rpl_percentage)
print("RPT:", rpt_percentage)
print("Random:", random_percentage)



# ============================================================
# Plot
# ============================================================

COLOR_RPL = "#d62728"
COLOR_RPT = "#1f77b4"
COLOR_RANDOM = "#000000"


fig, ax = plt.subplots(
    figsize=(5.5, 4.0)
)


ax.plot(
    iterations,
    rpl_percentage,
    color=COLOR_RPL,
    linestyle="-",
    marker="D",
    label="RPL"
)


ax.plot(
    iterations,
    rpt_percentage,
    color=COLOR_RPT,
    linestyle="--",
    marker="s",
    label="RPT"
)


ax.plot(
    iterations,
    random_percentage,
    color=COLOR_RANDOM,
    linestyle="-.",
    marker="^",
    label="Random Init"
)



ax.set_xlabel(
    "NNDescent Iteration"
)


ax.set_ylabel(
    "% of points with\napprox. factor ≤ 1.1"
)

ax.set_xticks(iterations)

ax.set_ylim(
    0,
    105
)


ax.grid(
    True,
    linestyle=":",
    alpha=0.6
)



ax.legend(
    frameon=False,
    loc="lower right"
)



fig.subplots_adjust(
    left=0.16,
    right=0.98,
    bottom=0.15,
    top=0.95
)



plt.savefig(
    "percentage_AF_threshold.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()