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


# rpl = load_pkl("RPL_l2normalized.pkl")
# rpt = load_pkl("RPT_l2normalized.pkl")
# annoy = load_pkl("Annoy_l2normalized.pkl")
# random = load_pkl("Random_l2normalized.pkl")
# gt_sim = np.load(
#     "PATH_TO_DATA/codesearchnet_Cosine_k_100_distances.npy"
# )

gt_sim = np.load("PATH_TO_DATA/word2vec_Cosine_k_100_distances.npy")

rpl = load_pkl("RPL_cosine_word.pkl")
rpt = load_pkl("RPT_l2normalized_word.pkl")
annoy = load_pkl("Annoy_l2normalized_word.pkl")
random = load_pkl("Random_l2normalized_word.pkl")
# # cosine similarity -> cosine distance
# gt_dist = 1 - gt_similarity


quantile1=0.95
quantile2=0.99
k_=1
gt_similar = gt_sim[:, :50]
gt_similar = np.clip(
    gt_similar,
    -1.0,
    1.0
)

gt_dist = np.sqrt(
    2 - 2 * gt_similar
)
# print(gt_dist[:5,:50])

iterations = np.arange(5)



# ============================================================
# Compute upper quantile approximation factor
# ============================================================

def get_quantile_ratio(result, quantile):

    values = []


    for t in iterations:

        approx_dist = result[t]["dist"]
        print(
            "iteration:",
            t,
            "shape:",
            approx_dist.shape
        )


        # remove self if exists
        if approx_dist.shape[1] == 50:
            approx_dist = approx_dist[:, :]


        # ----------------------------------------------------
        # approximation factor
        # ----------------------------------------------------

        ratio = (
                approx_dist[:, k_]
                /
                gt_dist[:, k_]
        )

        # remove invalid values
        ratio = np.log(ratio[np.isfinite(ratio)])


        # approximation factor >= 1
        # ratio = np.maximum(
        #     ratio,
        #     1.0
        # )


        print(
            "quantile",
            quantile,
            "min:",
            ratio.min(),
            "max:",
            ratio.max()
        )


        # value = np.quantile(
        #     ratio,
        #     quantile
        # )
        value = (np.quantile(ratio, quantile))

        print(
            "Q value:",
            value
        )


        values.append(value)


    return values



# ============================================================
# Compute Q95 and Q99
# ============================================================

rpl_q95 = get_quantile_ratio(rpl, quantile1)
rpt_q95 = get_quantile_ratio(rpt, quantile1)
random_q95 = get_quantile_ratio(random, quantile1)
annoy_q95 = get_quantile_ratio(annoy, quantile1)

rpl_q99 = get_quantile_ratio(rpl, quantile2)
rpt_q99 = get_quantile_ratio(rpt, quantile2)
random_q99 = get_quantile_ratio(random, quantile2)
annoy_q99 = get_quantile_ratio(annoy, quantile2)


print("\n====================")
print("Q95")
print("RPL:", rpl_q95)
print("RPT:", rpt_q95)
print("Random:", random_q95)


print("\n====================")
print("Q99")
print("RPL:", rpl_q99)
print("RPT:", rpt_q99)
print("Random:", random_q99)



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
# Q95
# ============================================================

ax = axes[0]


ax.plot(
    iterations,
    rpl_q95,
    color=COLOR_RPL,
    linestyle="-",
    marker="D",
    label="RPL"
)

ax.plot(
    iterations,
    rpt_q95,
    color=COLOR_RPT,
    linestyle="--",
    marker="s",
    label="RPT"
)

ax.plot(
    iterations,
    annoy_q95,
    color=COLOR_ANNOY,
    marker="o",
    linestyle=":",
    label="ANNOY"
)
ax.plot(
    iterations,
    random_q95,
    color=COLOR_RANDOM,
    linestyle="-.",
    marker="^",
    label="Random Init"
)

ax.set_title(
    r"$Q_{0.95}$",
    pad=12
)


ax.set_xlabel(
    "NNDescent Iteration"
)


ax.set_ylabel(
    "Log approximation ratio"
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
# Q99
# ============================================================

ax = axes[1]


ax.plot(
    iterations,
    rpl_q99,
    color=COLOR_RPL,
    linestyle="-",
    marker="D",
    label="RPL"
)

ax.plot(
    iterations,
    rpt_q99,
    color=COLOR_RPT,
    linestyle="--",
    marker="s",
    label="RPT"
)
ax.plot(
    iterations,
    annoy_q99,
    color=COLOR_ANNOY,
    marker="o",
    linestyle=":",
    label="ANNOY"
)
ax.plot(
    iterations,
    random_q99,
    color=COLOR_RANDOM,
    linestyle="-.",
    marker="^",
    label="Random Init"
)


ax.set_title(
    r"$Q_{0.99}$",
    pad=12
)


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

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4,
    frameon=False,
    bbox_to_anchor=(0.5, 1.06)
)



# ============================================================
# Layout
# ============================================================

fig.subplots_adjust(
    left=0.10,
    right=0.98,
    bottom=0.18,
    top=0.86,
    wspace=0.25
)



plt.savefig(
    "upper_quantile_log_approximation_factor_50NN_word.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()