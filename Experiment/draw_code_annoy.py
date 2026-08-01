import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Dataset Selection
# ============================================================

# data = "Word"

data = "codesearchnet"
# data = "landmark"



# ============================================================
# CSV files
# ============================================================

csv_files = {

    "RPL":
        f"{data}_result/approx_join_centering/approx_join_seed72_50NN.csv",

    "ANNOY":
        "Annoy_NNDescent_L2all.csv",

}



# ============================================================
# Parameters
# ============================================================

PARAMS = {


    # Common
    "Dataset":
        data,


    # =====================
    # RPL parameters
    # =====================

    "RPL_Method":
        "8 approx_join",

    "RPL_TopK":
        50,

    "RPL_top_m":
        25,

    "RPL_iProbe":
        3,

    "RPL_qProbe":
        1,

    "RPL_distance":
        "Cosine",

    "RPL_centering":
        True,



    # =====================
    # ANNOY parameters
    # =====================

    "ANNOY_L":
        8,

    "ANNOY_search_k":
        200,

}



# ============================================================
# Style
# ============================================================

plt.rcParams.update({

    "font.family": "serif",

    "font.serif":
        ["Times New Roman", "Times"],

    "mathtext.fontset":
        "stix",


    "font.size": 14,

    "axes.labelsize": 15,

    "axes.titlesize": 15,


    "xtick.labelsize": 13,

    "ytick.labelsize": 13,


    "legend.fontsize": 12,


    "lines.linewidth": 1.8,

    "lines.markersize": 7,

})



colors = {

    "RPL":
        "#d62728",

    "ANNOY":
        "#2ca02c",

}


markers = {

    "RPL":
        "D",

    "ANNOY":
        "o",

}



# ============================================================
# Load and filter CSV
# ============================================================

def load_csv(path, method):


    df = pd.read_csv(path)



    # ========================================================
    # RPL
    # ========================================================

    if method == "RPL":


        df = df[

            (df["Dataset"]
             ==
             PARAMS["Dataset"])

            &

            (df["Method"]
             ==
             PARAMS["RPL_Method"])

            &

            (df["TopK"]
             ==
             PARAMS["RPL_TopK"])

            &

            (df["top_m"]
             ==
             PARAMS["RPL_top_m"])

            &

            (df["iProbe"]
             ==
             PARAMS["RPL_iProbe"])

            &

            (df["qProbe"]
             ==
             PARAMS["RPL_qProbe"])

            &

            (df["distance"]
             ==
             PARAMS["RPL_distance"])

            &

            (df["centering"]
             ==
             PARAMS["RPL_centering"])

            ]



    # ========================================================
    # ANNOY
    # ========================================================

    elif method == "ANNOY":


        df = df[

            (df["Dataset"]
             ==
             PARAMS["Dataset"])

            &

            (df["L"]
             ==
             PARAMS["ANNOY_L"])

            &

            (df["search_k"]
             ==
             PARAMS["ANNOY_search_k"])

            ]



    if len(df) == 0:

        print("\nNo data found for:", method)

        raise ValueError(
            "Empty dataframe"
        )



    # only iteration 0-6

    df = df[

        (df["NNDescent Iterations"] >= 0)

        &

        (df["NNDescent Iterations"] <= 6)

        ]



    df = df.sort_values(
        "NNDescent Iterations"
    )


    return df




# ============================================================
# Plot Recall + Distance
# ============================================================

def plot():


    fig, axes = plt.subplots(

        1,

        2,

        figsize=(10,4)

    )



    for method, file in csv_files.items():


        df = load_csv(
            file,
            method
        )



        x = df[
            "NNDescent Iterations"
        ]



        # -------------------------
        # Recall
        # -------------------------

        axes[0].plot(

            x,

            df["NNDescent Accuracy"],

            color=colors[method],

            marker=markers[method],

            label=method

        )



        # -------------------------
        # Distance computation
        # -------------------------

        axes[1].plot(

            x,

            df["Distance computation"],

            color=colors[method],

            marker=markers[method],

            label=method

        )



    # ========================================================
    # Left figure
    # ========================================================

    axes[0].set_title(
        "Recall@50"
    )


    axes[0].set_xlabel(
        "NNDescent Iterations"
    )


    axes[0].set_ylabel(
        "Recall@50"
    )


    axes[0].set_xticks(
        range(7)
    )


    axes[0].grid(
        True,
        linestyle=":",
        alpha=0.6
    )



    # ========================================================
    # Right figure
    # ========================================================

    axes[1].set_title(
        "Distance computation"
    )


    axes[1].set_xlabel(
        "NNDescent Iterations"
    )


    axes[1].set_ylabel(
        "Distance computation"
    )


    axes[1].set_xticks(
        range(7)
    )


    axes[1].grid(
        True,
        linestyle=":",
        alpha=0.6
    )



    # ========================================================
    # Legend
    # ========================================================

    handles, labels = axes[1].get_legend_handles_labels()


    fig.legend(

        handles,

        labels,

        loc="upper center",

        ncol=2,

        frameon=False,

        bbox_to_anchor=(0.5,1.08)

    )



    # ========================================================
    # Title + layout
    # ========================================================

    fig.suptitle(

        f"{data}: RPL vs ANNOY",

        y=1.12

    )



    fig.subplots_adjust(

        left=0.08,

        right=0.98,

        bottom=0.18,

        top=0.82,

        wspace=0.25

    )



    plt.savefig(

        f"{data}_recall_distance_comparison.png",

        dpi=300,

        bbox_inches="tight"

    )


    plt.show()



# ============================================================
# Run
# ============================================================

plot()