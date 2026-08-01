
import numpy as np
import time
import csv
import os
import utils   # 你之前一直在用的 mmap_bin

# =====================================================
# Dataset config
# =====================================================
import faiss
faiss.omp_set_num_threads(32)

dataset_name = "codesearchnet"

bin_file = "PATH_TO_DATA/codesearchnet-768-cosine.bin"
gt_file  = "PATH_TO_DATA/codesearchnet_Cosine_k_100_indices.npy"

n = 1374067
d = 768
k = 50
# dataset_name = "word"
# bin_file = "PATH_TO_DATA/word2vec_X_1000000_300.npy"
# gt_file  = "PATH_TO_GT/word2vec_Cosine_k_100_indices.npy"
# n = 1000000
# d = 300
# k = 50
# IVF parameters (可以后面 sweep)
nlist = 2048     # IVF 聚类中心数
nprobe = 8      # 查询时 probe 的 cluster 数

out_csv = "faiss_ivf_all_results.csv"

# =====================================================
# Load data
# =====================================================
print("Loading dataset ...")
X = utils.mmap_bin(bin_file, n, d).astype(np.float32)

print("Normalizing (cosine → inner product)...")
faiss.normalize_L2(X)

print("Loading GT ...")
gt = np.load(gt_file)[:, :k]   # (n, k)

# =====================================================
# Build IVF index
# =====================================================
quantizer = faiss.IndexFlatIP(d)
index = faiss.IndexIVFFlat(
    quantizer,
    d,
    nlist,
    faiss.METRIC_INNER_PRODUCT
)

print(f"Training IVF (nlist={nlist}) ...")
t0 = time.time()
index.train(X)
index.add(X)
build_time = time.time() - t0

print(f"Build time: {build_time:.2f} s")

# =====================================================
# Query
# =====================================================
index.nprobe = nprobe

print(f"Querying (nprobe={nprobe}) ...")
t0 = time.time()
D, I = index.search(X, k)
query_time = time.time() - t0

print(f"Query time: {query_time:.2f} s")

# =====================================================
# Recall@k
# =====================================================
print("Computing recall@10 ...")
correct = 0
for i in range(n):
    correct += len(set(I[i]) & set(gt[i]))

recall = correct / (n * k)

print(f"Recall@{k}: {recall:.4f}")

# =====================================================
# Save to CSV
# =====================================================
write_header = not os.path.exists(out_csv)

with open(out_csv, "a", newline="") as f:
    writer = csv.writer(f)
    if write_header:
        writer.writerow([
            "dataset", "k", "nlist", "nprobe",
            "build_time_sec", "query_time_sec",
            "recall"
        ])
    writer.writerow([
        dataset_name, k, nlist, nprobe,
        build_time, query_time, recall
    ])

print(f"Saved results to {out_csv}")
