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
print("Faiss threads:", faiss.omp_get_max_threads())

# =====================================================
# Dataset config
# =====================================================
#
dataset_name = "codesearchnet"
bin_file = "PATH_TO_DATA/codesearchnet-768-cosine.bin"
gt_file  = "PATH_TO_DATA/codesearchnet_Cosine_k_100_indices.npy"
n = 1374067
d = 768

#
# dataset_name = "word"
# bin_file = "PATH_TO_DATA/word2vec_X_1000000_300.npy"
# gt_file  = "PATH_TO_GT/word2vec_Cosine_k_100_indices.npy"
# n = 1000000
# d = 300



# =====================================================
# IVFPQ parameters
# =====================================================
k=20
nlist = 1024
m = 96         # PQ subquantizers 96 or 100
nbits = 8       # bits per subvector
nprobe_list = [32]

out_csv = "faiss_ivfpq_all_results.csv"

# =====================================================
# Load data
# =====================================================
print("Loading dataset ...")
X = utils.mmap_bin(bin_file, n, d).astype(np.float32)

print("Normalizing (cosine → IP)...")
faiss.normalize_L2(X)

print("Loading GT ...")
gt = np.load(gt_file)[:, :k]

# =====================================================
# Build IVFPQ index
# =====================================================
quantizer = faiss.IndexFlatIP(d)
index = faiss.IndexIVFPQ(
    quantizer,
    d,
    nlist,
    m,
    nbits,
    faiss.METRIC_INNER_PRODUCT
)

print(f"Training IVFPQ (nlist={nlist}, m={m}, nbits={nbits}) ...")
t0 = time.time()
index.train(X)
index.add(X)
build_time = time.time() - t0

print(f"Build time: {build_time:.2f} s")

# =====================================================
# Query + evaluation
# =====================================================
write_header = not os.path.exists(out_csv)

with open(out_csv, "a", newline="") as f:
    writer = csv.writer(f)
    if write_header:
        writer.writerow([
            "dataset", "k",
            "nlist", "m", "nbits", "nprobe",
            "build_time_sec", "query_time_sec",
            "recall"
        ])

    for nprobe in nprobe_list:
        print(f"\nQuerying nprobe={nprobe} ...")
        index.nprobe = nprobe

        t0 = time.time()
        D, I = index.search(X, k)
        query_time = time.time() - t0

        # Recall@k
        correct = 0
        for i in range(n):
            correct += len(set(I[i]) & set(gt[i]))
        recall = correct / (n * k)

        print(f"nprobe={nprobe} | query_time={query_time:.2f}s | recall={recall:.4f}")

        writer.writerow([
            dataset_name, k,
            nlist, m, nbits, nprobe,
            build_time, query_time,
            recall
        ])

print(f"\nSaved results to {out_csv}")
