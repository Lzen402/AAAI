import utils
import numpy as np
import timeit
import pandas as pd

from pynndescent import NNDescent
from annoy import AnnoyIndex
from concurrent.futures import ThreadPoolExecutor



dataset_paths = {

    "landmark": {
        "bin_file": "PATH_TO_DATA/landmark-dino-768-cosine.bin",
        "n": 760757,
        "d": 768,
        "gt_file": "PATH_TO_DATA/landmark_Cosine_k_100_indices.npy",
        "metric": "cosine",
        "loader": "bin"
    },


    "Word": {
        "bin_file": "PATH_TO_DATA/word2vec_X_1000000_300.npy",
        "n": 1000000,
        "d": 300,
        "gt_file": "PATH_TO_GT/word2vec_Cosine_k_100_indices.npy",
        "metric": "cosine",
        "loader": "npy"
    },


    "codesearchnet": {
        "bin_file": "PATH_TO_DATA/codesearchnet-768-cosine.bin",
        "n": 1374067,
        "d": 768,
        "gt_file": "PATH_TO_DATA/codesearchnet_Cosine_k_100_indices.npy",
        "metric": "cosine",
        "loader": "bin"
    },


    "Glove": {
        "bin_file": "PATH_TO_DATA/Glove_X_1183514_200.bin",
        "n": 1183514,
        "d": 200,
        "gt_file": "PATH_TO_GT/Glove200_Cosine_k_100_indices.npy",
        "metric": "cosine",
        "loader": "bin"
    }
}




# ===================================
# Unified dataset loader
# ===================================

def load_dataset(cfg):


    n = cfg["n"]
    d = cfg["d"]
    if cfg["loader"] == "bin":


        X = utils.mmap_bin(
            cfg["bin_file"],
            n,
            d
        )
    elif cfg["loader"] == "npy":
        X = np.load(
            cfg["bin_file"],
            mmap_mode="r"
        )
    else:
        raise ValueError(
            "Unknown loader"
        )
    # convert read-only mmap
    # into writable float32 array

    X = np.array(
        X,
        dtype=np.float32,
        copy=True
    )



    if cfg["metric"].lower() == "cosine":
        norms = np.linalg.norm(
            X,
            axis=1,
            keepdims=True
        )
        norms[norms == 0] = 1.0
        X /= norms
    return X


# ===================================
# Annoy initialization
# ===================================

def annoy_init_graph(
        X,
        k,
        metric="cosine",
        n_trees=4,
        search_k=None,
        n_threads=32,
        seed=42,
        verbose=True
):


    X = np.asarray(X)


    n, d = X.shape



    if metric.lower() == "cosine":

        annoy_metric = "angular"

    else:

        annoy_metric = "euclidean"




    n_requested = k + 1



    if search_k is None:

        effective_search_k = (
                n_trees *
                n_requested
        )

    else:

        effective_search_k = int(search_k)




    if verbose:

        print()
        print("Building Annoy")
        print("trees:", n_trees)
        print("search_k:", effective_search_k)



    annoy_index = AnnoyIndex(
        d,
        annoy_metric
    )



    annoy_index.set_seed(seed)



    # build

    start = timeit.default_timer()



    for i in range(n):

        annoy_index.add_item(
            i,
            X[i]
        )



    annoy_index.build(
        n_trees,
        n_jobs=n_threads
    )



    build_time = (
            timeit.default_timer()
            -
            start
    )



    # query


    init_indices = np.empty(
        (n,k),
        dtype=np.int32
    )



    def query_one(i):


        ids = annoy_index.get_nns_by_item(
            i,
            n_requested,
            search_k=effective_search_k
        )


        ids = [
            x for x in ids
            if x != i
        ]


        return (
            i,
            np.asarray(
                ids[:k],
                dtype=np.int32
            )
        )



    start = timeit.default_timer()



    with ThreadPoolExecutor(
            max_workers=n_threads
    ) as executor:


        for i, ids in executor.map(
                query_one,
                range(n)
        ):

            init_indices[i] = ids




    query_time = (
            timeit.default_timer()
            -
            start
    )



    return (
        init_indices,
        build_time,
        query_time
    )

# ===================================
# Main Experiment
# ===================================

if __name__ == "__main__":

    # =========================
    # Dataset
    # =========================
    dataset_name = "Word"
    # landmark
    # Word
    # codesearchnet
    # Glove
    cfg = dataset_paths[dataset_name]
    X = load_dataset(cfg)

    print(
        "Dataset:",
        dataset_name
    )

    print(
        "Shape:",
        X.shape
    )

    print(
        "dtype:",
        X.dtype
    )



    # =========================
    # Ground truth
    # =========================

    exact_kNN = np.load(
        cfg["gt_file"]
    )



    n_threads = 32


    k = 50



    # remove query itself

    exact_kNN = exact_kNN[:,1:k+1]



    # =========================
    # Parameters
    # =========================


    annoy_n_trees_list = [8]
    annoy_search_multiplier_list = [1]
    iterations = [0]
    seed = 42
    results = []
    # =========================
    # Experiment
    # =========================
    for annoy_n_trees in annoy_n_trees_list:
        for annoy_search_multiplier in annoy_search_multiplier_list:
            annoy_search_k = (
                    100
            )
            (
                annoy_indices,
                annoy_build_time,
                annoy_query_time

            ) = annoy_init_graph(
                X,
                k=k,
                metric="cosine",
                n_trees=annoy_n_trees,
                search_k=annoy_search_k,
                n_threads=n_threads,
                seed=seed
            )
            init_time = (
                    annoy_build_time
                    +
                    annoy_query_time
            )

            print( "Annoy initialization finished")
            print("Build time:",annoy_build_time)
            print("Query time:",annoy_query_time)
            # =====================
            # NNDescent refinement
            # =====================
            for t in iterations:
                start = timeit.default_timer()
                annoy_knn_indices, _ = NNDescent(
                    X,
                    n_neighbors=k,
                    random_state=seed,
                    tree_init=False,
                    init_graph=annoy_indices,
                    metric="cosine",
                    n_iters=t,
                    n_jobs=n_threads
                ).neighbor_graph

                refinement_time = (
                        timeit.default_timer()
                        -
                        start
                )
                recall = utils.getAcc(
                    annoy_knn_indices,
                    exact_kNN
                )
                total_time = (
                        init_time
                        +
                        refinement_time
                )
                print(f"""
                        Dataset={dataset_name}
                        Trees={annoy_n_trees}
                        Multiplier={annoy_search_multiplier}
                        SearchK={annoy_search_k}
                        Iter={t}
                        Recall={recall:.4f}
                        Init={init_time:.4f}s
                        Refine={refinement_time:.4f}s
                        Total={total_time:.4f}s
                        """
                )

                results.append({
                    "Dataset":
                        dataset_name,
                    "k":
                        k,
                    "AnnoyTrees":
                        annoy_n_trees,
                    "SearchMultiplier":
                        annoy_search_multiplier,
                    "SearchK":
                        annoy_search_k,
                    "Iteration":
                        t,
                    "Recall":
                        recall,
                    "BuildTime":
                        annoy_build_time,
                    "QueryTime":
                        annoy_query_time,
                    "InitTime":
                        init_time,
                    "RefineTime":
                        refinement_time,
                    "TotalTime":
                        total_time

                })



    # =========================
    # Save CSV
    # =========================

    import os

    df = pd.DataFrame(results)

    output_file = "Annoy_NNDescent.csv"

    if os.path.exists(output_file):

        df.to_csv(
            output_file,
            mode="a",
            header=False,
            index=False
        )

    else:

        df.to_csv(
            output_file,
            index=False
        )


    print(
        "\nSaved:",
        output_file
    )

    print(df)