import numpy as np
import time
import csv
import os
import utils
import faiss

# =====================================================
# Faiss IVF (L2)
# =====================================================

faiss.omp_set_num_threads(32)

# =====================================================
# Dataset
# =====================================================

dataset_name = "codesearchnet"

bin_file = "PATH_TO_DATA/codesearchnet-768-cosine.bin"
gt_file = "PATH_TO_DATA/codesearchnet_L2_k_100_indices.npy"

n = 1374067
d = 768
k = 50

# =====================================================
# 如果测试其它数据集，取消下面注释
# =====================================================

# dataset_name = "Glove"
#
# bin_file = "PATH_TO_DATA/Glove_X_1183514_200.bin"
# gt_file = "PATH_TO_DATA/Glove_l2_k_100_indices.npy"
#
# n = 1183514
# d = 200
# k = 50


# dataset_name = "landmark"
#
# bin_file = "PATH_TO_DATA/landmark-dino-768-cosine.bin"
# gt_file = "PATH_TO_DATA/landmark_L2_k_100_indices.npy"
#
# n = 760757
# d = 768
# k = 50


# =====================================================
# IVF Parameters
# =====================================================

nlist = 1024
nprobe = 4

out_csv = "faiss_ivf_l2_results.csv"

# =====================================================
# Load Dataset
# =====================================================

print("Loading dataset...")

X = utils.mmap_bin(
    bin_file,
    n,
    d
).astype(np.float32)

print("Shape:", X.shape)

# =====================================================
# （可选）检查是否已经归一化
# =====================================================

norms = np.linalg.norm(X[:1000], axis=1)

print(
    "Norm(min/mean/max):",
    norms.min(),
    norms.mean(),
    norms.max()
)

# =====================================================
# Load GT
# =====================================================

print("Loading Ground Truth...")

gt = np.load(gt_file)

# 去掉自己
gt = gt[:, 1:k+1]

# =====================================================
# Build IVF-L2
# =====================================================

print()

print("Building IVF-L2")

quantizer = faiss.IndexFlatL2(d)

index = faiss.IndexIVFFlat(
    quantizer,
    d,
    nlist,
    faiss.METRIC_L2
)

t0 = time.time()

index.train(X)

index.add(X)

build_time = time.time() - t0

print(f"Build Time : {build_time:.2f} s")

# =====================================================
# Query
# =====================================================

index.nprobe = nprobe

print()

print(f"Searching (nprobe={nprobe})")

t0 = time.time()

D, I = index.search(
    X,
    k + 1
)

query_time = time.time() - t0

print(f"Query Time : {query_time:.2f} s")

# =====================================================
# Remove self
# =====================================================

indices = np.empty((n, k), dtype=np.int64)

for i in range(n):

    ids = I[i]

    ids = ids[ids != i]

    indices[i] = ids[:k]

# =====================================================
# Recall
# =====================================================

print()

print("Computing Recall...")

correct = 0

for i in range(n):

    correct += len(
        set(indices[i]) &
        set(gt[i])
    )

recall = correct / (n * k)

print(f"Recall@{k}: {recall:.4f}")

total_time = build_time + query_time

print()

print("===============================")
print("Dataset     :", dataset_name)
print("k           :", k)
print("nlist       :", nlist)
print("nprobe      :", nprobe)
print("Build Time  :", build_time)
print("Query Time  :", query_time)
print("Total Time  :", total_time)
print("Recall      :", recall)
print("===============================")

# =====================================================
# Save CSV
# =====================================================

header = [
    "Dataset",
    "k",
    "nlist",
    "nprobe",
    "BuildTime",
    "QueryTime",
    "TotalTime",
    "Recall"
]

row = [
    dataset_name,
    k,
    nlist,
    nprobe,
    build_time,
    query_time,
    total_time,
    recall
]

write_header = not os.path.exists(out_csv)

with open(out_csv, "a", newline="") as f:

    writer = csv.writer(f)

    if write_header:
        writer.writerow(header)

    writer.writerow(row)

print()

print("Saved to:", out_csv)