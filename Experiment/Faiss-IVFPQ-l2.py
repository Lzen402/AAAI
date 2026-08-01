import faiss
import numpy as np
import time
import csv
import os
import utils


# =====================================================
# Thread control
# =====================================================

faiss.omp_set_num_threads(32)

print(
    "Faiss threads:",
    faiss.omp_get_max_threads()
)


# =====================================================
# Dataset config
# =====================================================

dataset_name = "codesearchnet"

bin_file = "PATH_TO_DATA/codesearchnet-768-cosine.bin"

gt_file = "PATH_TO_DATA/codesearchnet_L2_k_100_indices.npy"

n = 1374067

d = 768



# =====================================================
# IVFPQ parameters
# =====================================================

k = 50

# IVF
nlist = 1024

# PQ
m = 96

nbits = 8


# Query parameters
nprobe_list = [
    32

]


out_csv = "faiss_ivfpq_l2_results.csv"



# =====================================================
# Load Dataset
# =====================================================

print("Loading dataset ...")


X = utils.mmap_bin(
    bin_file,
    n,
    d
).astype(np.float32)


print(
    "Dataset shape:",
    X.shape
)


print(
    "dtype:",
    X.dtype
)


# =====================================================
# Check normalization
# =====================================================

norms = np.linalg.norm(
    X[:1000],
    axis=1
)

print(
    "Norm statistics:",
    norms.min(),
    norms.mean(),
    norms.max()
)


# =====================================================
# Load Ground Truth
# =====================================================

print("Loading GT ...")


gt = np.load(gt_file)


# remove self
gt = gt[:, 1:k+1]


print(
    "GT shape:",
    gt.shape
)



# =====================================================
# Build IVFPQ-L2
# =====================================================

print()

print(
    f"Training IVFPQ "
    f"(nlist={nlist}, m={m}, nbits={nbits})"
)


quantizer = faiss.IndexFlatL2(d)


index = faiss.IndexIVFPQ(
    quantizer,
    d,
    nlist,
    m,
    nbits,
    faiss.METRIC_L2
)



t0 = time.time()


index.train(X)

index.add(X)


build_time = time.time() - t0


print(
    f"Build time: {build_time:.2f}s"
)



# =====================================================
# Query + Evaluation
# =====================================================


write_header = not os.path.exists(out_csv)


with open(
        out_csv,
        "a",
        newline=""
) as f:


    writer = csv.writer(f)


    if write_header:

        writer.writerow(
            [
                "dataset",
                "k",
                "nlist",
                "m",
                "nbits",
                "nprobe",
                "build_time_sec",
                "query_time_sec",
                "recall"
            ]
        )



    for nprobe in nprobe_list:


        print()

        print(
            f"Querying nprobe={nprobe}"
        )


        index.nprobe = nprobe



        t0 = time.time()


        # search k+1
        # because query itself is included

        D, I = index.search(
            X,
            k + 1
        )


        query_time = time.time() - t0



        # =============================
        # Remove self
        # =============================

        pred = np.empty(
            (n, k),
            dtype=np.int64
        )


        for i in range(n):

            ids = I[i]

            ids = ids[ids != i]

            pred[i] = ids[:k]



        # =============================
        # Recall@k
        # =============================

        print(
            "Computing recall..."
        )


        correct = 0


        for i in range(n):

            correct += len(
                set(pred[i])
                &
                set(gt[i])
            )


        recall = correct / (n * k)



        total_time = (
                build_time
                +
                query_time
        )



        print(
            f"nprobe={nprobe} | "
            f"query={query_time:.2f}s | "
            f"recall={recall:.4f}"
        )



        writer.writerow(
            [
                dataset_name,
                k,
                nlist,
                m,
                nbits,
                nprobe,
                build_time,
                query_time,
                recall
            ]
        )



print()

print(
    "Saved results to:",
    out_csv
)