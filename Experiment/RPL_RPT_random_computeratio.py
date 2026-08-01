import os
import gc
import pickle
import psutil
import numpy as np
import faiss
import utils

from pynndescent import NNDescent
import FalconnLite

from annoy import AnnoyIndex
from concurrent.futures import ThreadPoolExecutor

# ============================================================
# Thread setting
# ============================================================

num_threads = 64

os.environ["OMP_NUM_THREADS"] = str(num_threads)
os.environ["MKL_NUM_THREADS"] = str(num_threads)

# ============================================================
# Dataset
# ============================================================

# dataset = {
#     "bin_file": "PATH_TO_DATA/codesearchnet-768-cosine.bin",
#     "n": 1374067,
#     "d": 768,
#     "metric": "l2"
# }

dataname="word"
dataset = {
    "bin_file": "PATH_TO_DATA/word2vec_X_1000000_300.npy",
    "n": 1000000, "d": 300,
    "metric": "l2"
}
# ============================================================
# Parameters
# ============================================================

output_dir = "approximation_ratio"
os.makedirs(output_dir, exist_ok=True)

# compute one more neighbour for possible self neighbour
k = 50
# final saved graph


iterations = [0,1,2,3,4,5,6]

# ---------------- RPL ----------------

D = 512
iProbe = 3
qProbe = 1
top_m = 25
n_repeats = 8

# ---------------- RPT ----------------

n_trees = 8
leaf_size = 25

# # ---------------- Annoy ----------------
#
annoy_trees = 8
annoy_search_k = annoy_trees * 25

seed = 42

# ============================================================
# Load data

print("Loading data...")

data_file = dataset["bin_file"]

# Automatically choose loader based on file extension
if data_file.endswith(".npy"):

    print("Detected NumPy (.npy) file")

    X = np.load(data_file)

elif data_file.endswith(".bin"):

    print("Detected binary (.bin) file")

    X = utils.mmap_bin(
        data_file,
        dataset["n"],
        dataset["d"]
    )

else:

    raise ValueError(
        f"Unsupported file format: {data_file}"
    )

# Ensure float32 contiguous array
X = np.asarray(
    X,
    dtype=np.float32,
    order="C"
)

print("Shape :", X.shape)
print("Dtype :", X.dtype)

# ============================================================
# Normalize
# ============================================================

X /= np.linalg.norm(
    X,
    axis=1,
    keepdims=True
)

n = X.shape[0]

# ============================================================
# Sanity check
# ============================================================

print("Vector 0 norm :", np.linalg.norm(X[0]))
print("Vector 1 norm :", np.linalg.norm(X[1]))
print("Dot(X0,X0)    :", np.dot(X[0], X[0]))
print("Dot(X1,X1)    :", np.dot(X[1], X[1]))

# ============================================================
# Compute kSigma
# ============================================================
#
# print("\n========== Computing kSigma ==========")
#
# faiss.omp_set_num_threads(num_threads)
#
# n_sample = min(100, n)
#
# rng = np.random.default_rng(42)
#
# sample_idx = rng.choice(
#     n,
#     size=n_sample,
#     replace=False
# ).astype(np.int64)
#
# faiss_index = faiss.IndexFlatL2(dataset["d"])
# faiss_index.add(X)
#
# d2_s, I_s = faiss_index.search(
#     X[sample_idx],
#     k
# )
#
# d_s = np.sqrt(d2_s[:,1:k])
#
# all_dists = d_s.reshape(-1)
#
# kSigma = float(
#     np.percentile(
#         all_dists,
#         100
#     )
# )
#
# print("kSigma =", kSigma)

# ============================================================
# Helper
# ============================================================

def save_graph(result, filename):

    with open(filename, "wb") as f:
        pickle.dump(result, f)

    print("Saved:", filename)


def print_memory(tag):

    gc.collect()

    mem = (
            psutil.Process(os.getpid())
            .memory_info()
            .rss
            / 1024**3
    )

    print(f"[{tag}] Memory = {mem:.2f} GB")



# ============================================================
# Annoy initialization
# ============================================================

def annoy_init_graph(
        X,
        k,
        n_trees=8,
        search_k=None,
        n_threads=32,
        seed=42
):

    n, d = X.shape

    annoy = AnnoyIndex(
        d,
        "euclidean"
    )

    annoy.set_seed(seed)

    for i in range(n):
        annoy.add_item(
            i,
            X[i]
        )

    annoy.build(
        n_trees,
        n_jobs=n_threads
    )

    if search_k is None:
        search_k = n_trees * (k + 1)

    init_graph = np.empty(
        (n, k),
        dtype=np.int32
    )

    def query(i):

        ids = annoy.get_nns_by_item(
            i,
            k + 1,
            search_k=search_k
        )

        ids = [
            x
            for x in ids
            if x != i
        ]

        return i, np.asarray(
            ids[:k],
            dtype=np.int32
        )

    with ThreadPoolExecutor(
            max_workers=n_threads
    ) as executor:

        for i, ids in executor.map(
                query,
                range(n)
        ):
            init_graph[i] = ids

    return init_graph
# ============================================================
# RPL
# ============================================================
#
# print("\n========== RPL ==========")
#
# rpl_result = {}
#
# index = FalconnLite.FalconnLite(
#     n,
#     dataset["d"]
# )
#
# index.set_params(
#     n_proj=D,
#     iProbe=iProbe,
#     top_m=top_m,
#     qProbe=qProbe,
#     distance="L2",
#     ker_n_features=512,
#     ker_sigma=kSigma,
#     verbose=True,
#     seed=-1,
#     n_threads=num_threads
# )
#
# index.centering = True
#
# print("Generating RPL initial graph")
#
# init_indices, _ = index.approx_join(
#     X,
#     topK=k,
#     n_repeats=n_repeats
# )
#
# for t in iterations:
#
#     print(f"\nRPL iteration {t}")
#
#     nn_index = NNDescent(
#         X,
#         n_neighbors=k,
#         random_state=seed,
#         tree_init=False,
#         init_graph=init_indices,
#         metric="l2",
#         n_iters=t,
#         n_jobs=num_threads
#     )
#
#     knn_indices, knn_dist = nn_index.neighbor_graph
#
#     knn_indices = knn_indices[:, :k]
#     knn_dist = knn_dist[:, :k]
#
#     rpl_result[t] = {
#         "indices": knn_indices,
#         "dist": knn_dist
#     }
#
#     del nn_index
#     del knn_indices
#     del knn_dist
#     gc.collect()
#
# save_graph(
#     rpl_result,
#     os.path.join(
#         output_dir,
#         f"RPL_l2normalized_{dataname}.pkl"
#     )
# )
#
# print_memory("After RPL")
#
# del init_indices
# del index
# gc.collect()
#
# # ============================================================
# # RPT
# # ============================================================
#
# print("\n========== RPT ==========")
#
# rpt_result = {}
#
# for t in iterations:
#
#     print(f"\nRPT iteration {t}")
#
#     nn_index = NNDescent(
#         X,
#         n_neighbors=k,
#         random_state=seed,
#         tree_init=True,
#         n_trees=n_trees,
#         leaf_size=leaf_size,
#         metric="l2",
#         n_iters=t,
#         n_jobs=num_threads
#     )
#
#     knn_indices, knn_dist = nn_index.neighbor_graph
#
#     knn_indices = knn_indices[:, :k]
#     knn_dist = knn_dist[:, :k]
#
#     rpt_result[t] = {
#         "indices": knn_indices,
#         "dist": knn_dist
#     }
#
#     del nn_index
#     del knn_indices
#     del knn_dist
#     gc.collect()
#
# save_graph(
#     rpt_result,
#     os.path.join(
#         output_dir,
#         f"RPT_l2normalized_{dataname}.pkl"
#     )
# )
#
# print_memory("After RPT")
# # ============================================================
# # Random
# # ============================================================
#
# print("\n========== Random ==========")
#
# random_result = {}
#
# for t in iterations:
#
#     print(f"\nRandom iteration {t}")
#
#     nn_index = NNDescent(
#         X,
#         n_neighbors=k,
#         random_state=seed,
#         tree_init=False,
#         metric="l2",
#         n_iters=t,
#         n_jobs=num_threads
#     )
#
#     knn_indices, knn_dist = nn_index.neighbor_graph
#
#
#
#     knn_indices = knn_indices[:, :k]
#     knn_dist = knn_dist[:, :k]
#
#     random_result[t] = {
#         "indices": knn_indices,
#         "dist": knn_dist
#     }
#
#     del nn_index
#     del knn_indices
#     del knn_dist
#     gc.collect()
#
# save_graph(
#     random_result,
#     os.path.join(
#         output_dir,
#         f"Random_l2normalized_{dataname}.pkl"
#     )
# )
#
# print_memory("After Random")

# ============================================================
# Annoy
# ============================================================
#
# print("\n========== Annoy ==========")
#
# annoy_result = {}
#
# annoy_indices = annoy_init_graph(
#     X,
#     k=k,
#     n_trees=annoy_trees,
#     search_k=annoy_search_k,
#     n_threads=num_threads,
#     seed=seed
# )
#
# for t in iterations:
#
#     print(f"\nAnnoy iteration {t}")
#
#     nn_index = NNDescent(
#         X,
#         n_neighbors=k,
#         random_state=seed,
#         tree_init=False,
#         init_graph=annoy_indices,
#         metric="l2",
#         n_iters=t,
#         n_jobs=num_threads
#     )
#
#     knn_indices, knn_dist = nn_index.neighbor_graph
#
#
#     knn_indices = knn_indices[:, :k]
#     knn_dist = knn_dist[:, :k]
#
#     annoy_result[t] = {
#         "indices": knn_indices,
#         "dist": knn_dist
#     }
#
#     del nn_index
#     del knn_indices
#     del knn_dist
#     gc.collect()
#
# save_graph(
#     annoy_result,
#     os.path.join(
#         output_dir,
#         "Annoy_l2normalized_word.pkl"
#     )
# )
#
# print_memory("After Annoy")
#
# del annoy_indices
# gc.collect()
#
# # ============================================================
# # Finish
# # ============================================================


print("Threads =", num_threads)

print_memory("Program Finished")