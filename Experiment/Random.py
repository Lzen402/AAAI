import utils
import numpy as np
import timeit
from pynndescent import NNDescent
import csv
import os

if __name__ == '__main__':

    # ---------------- Only keep the 4 datasets you want ----------------
    dataset_paths = {
        # "Glove": {
        #     "bin_file": "PATH_TO_DATA/Glove_X_1183514_200.bin",
        #     "n": 1183514, "d": 200,
        #     "gt_file": "PATH_TO_DATA/Glove_l2_k_100_indices.npy"
        # },
        # "Word": {
        #     "bin_file": "PATH_TO_DATA/word2vec_X_1000000_300.npy",
        #     "n": 1000000, "d": 300,
        #     "gt_file": "PATH_TO_GT/word2vec_Cosine_k_100_indices.npy"
        # },
        # "codesearchnet": {
        #     "bin_file": "PATH_TO_DATA/codesearchnet-768-cosine.bin",
        #     "n": 1374067, "d": 768,
        #     "gt_file": "PATH_TO_DATA/codesearchnet_Cosine_k_100_indices.npy"
        # },
        # "landmark": {
        #     "bin_file": "PATH_TO_DATA/landmark-dino-768-cosine.bin",
        #     "n": 760757, "d": 768,
        #     "gt_file": "PATH_TO_DATA/landmark_Cosine_k_100_indices.npy"
        # },
        "codesearchnet": {
            "bin_file": "PATH_TO_DATA/codesearchnet-768-cosine.bin",
            "n": 1374067,
            "d": 768,
            "gt_file": "PATH_TO_DATA/codesearchnet_L2_k_100_indices.npy"
        }
    }

    # Seeds
    seed_list = [43]

    # K values and iterations
    k_list = [10, 20, 50]
    iter_list = list(range(0, 11))
    n_threads = 32
    method_name = "random_init"

    # ---------------- Loop: seed × dataset ----------------
    for seed in seed_list:
        print(f"\n\n=============== Running seed {seed} ===============\n")

        for dataset_name, info in dataset_paths.items():

            print(f"\n\n======== Dataset: {dataset_name} | Seed={seed} ========\n")

            # Load dataset
            X = utils.mmap_bin(info["bin_file"], info["n"], info["d"])
            exact_all = np.load(info["gt_file"])
            n = info["n"]

            # Output directory
            # output_dir = f"{dataset_name}_result/{method_name}"
            output_dir=f"L2/{dataset_name}"
            os.makedirs(output_dir, exist_ok=True)

            csv_file = f"{output_dir}/{method_name}_seed{seed}.csv"

            # Write header if file doesn't exist
            if not os.path.isfile(csv_file):
                with open(csv_file, mode='w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "Dataset", "Method", "Init Time(ms)",
                        "NNDescent Time(ms)", "Distance computation",
                        "Total Time(ms)", "NNDescent Iterations",
                        "NNDescent Accuracy", "TopK"
                    ])

            # Warm up
            print("------ Warm up NNDescent ------")
            NNDescent(X, n_neighbors=10, random_state=seed,
                      tree_init=False, metric="l2", n_iters=1, n_jobs=n_threads)
            print("------ Warm up End ------\n")

            # ---------------- Run K ----------------
            for k in k_list:
                print(f"\n====================== K = {k} ======================\n")

                exact_kNN = exact_all[:, 1:k+1]

                # iterations 0~10
                for t in iter_list:
                    print(f"==== Random Init | Iter={t} | k={k} ====")

                    t_start = timeit.default_timer()

                    index = NNDescent(
                        X, n_neighbors=k, random_state=seed,
                        tree_init=False, metric="l2",
                        n_iters=t, n_jobs=n_threads
                    )
                    knn_indices, _ = index.neighbor_graph

                    t_end = timeit.default_timer()

                    nn_time_ms = (t_end - t_start) * 1000
                    acc = utils.getAcc(knn_indices, exact_kNN)
                    dist_cost = getattr(index, "counter", 0) / n

                    print(f"    recall@{k}={acc:.4f} | time={nn_time_ms:.2f} ms")

                    # Save CSV
                    with open(csv_file, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            dataset_name,
                            method_name,
                            "0.00",
                            f"{nn_time_ms:.2f}",
                            dist_cost,
                            f"{nn_time_ms:.2f}",
                            t,
                            f"{acc:.4f}",
                            k
                        ])

            print(f"\n---- Finished {dataset_name} seed={seed} ----\n")
