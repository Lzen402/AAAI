import pickle
import utils
import numpy as np
import timeit
from pynndescent import NNDescent
import FalconnLite
import csv
import os

# ===== NEW =====
import faiss
import time


if __name__ == '__main__':
    # ---------------- Select Method ----------------
    method = "approx_join"

    # ---------------- Dataset Setup ----------------
    dataset_name = "codesearchnet"
    dataset_paths = {
        "Word": {
            "bin_file": "PATH_TO_DATA/word2vec_X_1000000_300.npy",
            "n": 1000000, "d": 300,
            "gt_file": "PATH_TO_GT/word2vec_Cosine_k_100_indices.npy",
        },
        "Glove": {
            "bin_file": "PATH_TO_DATA/Glove_X_1183514_200.bin",
            "n": 1183514, "d": 200,
            "gt_file": "PATH_TO_DATA/Glove_l2_k_100_indices.npy"
        },
        "codesearchnet": {
            "bin_file": "PATH_TO_DATA/codesearchnet-768-cosine.bin",
            "n": 1374067,
            "d": 768,
            "gt_file": "PATH_TO_DATA/codesearchnet_L2_k_100_indices.npy"
        },
        "landmark": {
            "bin_file": "PATH_TO_DATA/landmark-dino-768-cosine.bin",
            "n": 760757,
            "d": 768,
            "gt_file": "PATH_TO_DATA/landmark_L2_k_100_indices.npy"
        }
    }

    data_info = dataset_paths[dataset_name]
    bin_file = data_info["bin_file"]
    n, d, gt_file = data_info["n"], data_info["d"], data_info["gt_file"]

    # ---------------- Load Dataset ----------------
    X = utils.mmap_bin(bin_file, n, d)

    # ---------------- Output CSV ----------------
    output_dir = f"L2/{dataset_name}"
    os.makedirs(output_dir, exist_ok=True)
    csv_file = f"{output_dir}/{dataset_name}_l2$.csv"

    if not os.path.isfile(csv_file):
        with open(csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "Dataset", "Method",
                "Init Time(ms)",
                "Faiss Time(ms)",   # <-- 新增列
                "Construction distance cost per point",
                "NNDescent Time(ms)", "Distance computation",
                "Total Time(ms)", "NNDescent Iterations",
                "NNDescent Accuracy", "Number of random vector",
                "TopK", "iProbe", "top_m", "qProbe", "distance", "centering"
            ])

    # ---------------- Fixed Parameters ----------------
    D = 1024
    iProbe = 3
    qProbe = 1
    dist = "L2"
    kDim = 512
    kSigma = 1.07
    verbose = True
    seed = -1
    n_threads = 32
    iters = [0]
    n_repeats_list = [8]
    k_list = [50]

    for k in k_list:

        print(f"\n\n====================== K = {k} ======================\n")

        exact_kNN = np.load(gt_file, allow_pickle=True)
        exact_kNN = exact_kNN[:, 1:k+1]

        # ============================================================
        # Step 1: sample exact KNN 计算 kSigma + 记录 faiss 时间
        # ============================================================
        n_sample = min(50, n)
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(n, size=n_sample, replace=False).astype(np.int64)

        X_faiss = np.asarray(X, dtype=np.float32, order="C")

        t_faiss_start = time.perf_counter()

        faiss_index = faiss.IndexFlatL2(d)
        faiss_index.add(X_faiss)
        d2_s, I_s = faiss_index.search(X_faiss[sample_idx], k+1)

        t_faiss_end = time.perf_counter()
        faiss_time_ms = (t_faiss_end - t_faiss_start) * 1000.0

        exact_sample_neighbors = I_s[:, 1:k+1].astype(np.int64)

        d_s = np.sqrt(d2_s[:, 1:k+1])
        all_dists = d_s.reshape(-1)

        d_p10 = np.percentile(all_dists, 10)
        kSigma = float(d_p10)

        print(f"[Faiss] kSigma = {kSigma:.4f}")
        print(f"[Faiss] time = {faiss_time_ms:.2f} ms")

        topm_list = [25]

        for n_repeats in n_repeats_list:
            for top_m in topm_list:

                print(f"==== Running: n_repeats={n_repeats} | top_m={top_m} | k={k} ====")
                t_time = timeit.default_timer()
                index = FalconnLite.FalconnLite(n, d)
                index.set_params(
                    n_proj=D, iProbe=iProbe, top_m=top_m,
                    qProbe=qProbe, distance=dist,
                    ker_n_features=kDim, ker_sigma=kSigma,
                    verbose=verbose,
                    n_threads=n_threads, seed=seed
                )
                index.centering = True

                # ---------------- Init Phase ----------------
                t_init_start = timeit.default_timer()
                print("indexing time:", t_init_start - t_time)
                if method == "approx_join":
                    indices, distances = index.approx_join(X, topK=k, n_repeats=n_repeats)

                t_init_end = timeit.default_timer()

                init_time_ms = (t_init_end - t_init_start) * 1000
                init_acc = utils.getAcc(exact_kNN, indices)

                print(f"Init: {init_time_ms:.2f} ms | recall={init_acc:.4f}")

                # ============================================================
                # 用 exactKNN 覆盖 sample 行
                # ============================================================
                indices = np.asarray(indices, dtype=np.int64)
                indices[sample_idx,:k] = exact_sample_neighbors

                # ---------------- NNDescent ----------------
                for t in iters:

                    t_nn_start = timeit.default_timer()

                    index1 = NNDescent(
                        X, n_neighbors=k, random_state=42,
                        tree_init=False, init_graph=indices,
                        metric="l2", n_iters=t, n_jobs=n_threads
                    )

                    knn_indices, _ = index1.neighbor_graph
                    t_nn_end = timeit.default_timer()

                    nn_time_ms = (t_nn_end - t_nn_start) * 1000.0

                    # 关键修改：Total 要包含 faiss_time
                    total_time_ms = init_time_ms + nn_time_ms + faiss_time_ms

                    acc = utils.getAcc(knn_indices, exact_kNN)

                    with open(csv_file, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            dataset_name,
                            f"{n_repeats} {method}",
                            f"{init_time_ms:.2f}",
                            f"{faiss_time_ms:.2f}",
                            0,
                            f"{nn_time_ms:.2f}",
                            getattr(index1, "counter", 0) / n,
                            f"{total_time_ms:.2f}",
                            t,
                            f"{acc:.4f}",
                            D,
                            k,
                            iProbe,
                            top_m,
                            qProbe,
                            dist,
                            index.centering
                        ])