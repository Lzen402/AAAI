import os
import gc
import time
import pickle
import psutil
import pandas as pd
import numpy as np
import utils
from pynndescent import NNDescent
import FalconnLite

# ============================================================
# Thread setting
# ============================================================

num_threads = 32

os.environ["OMP_NUM_THREADS"] = str(num_threads)
os.environ["MKL_NUM_THREADS"] = str(num_threads)

# ============================================================
# Dataset
# ============================================================

dataname = "word"

dataset = {
    "bin_file": "PATH_TO_DATA/word2vec_X_1000000_300.npy",
    "n": 1000000,
    "d": 300,
    "metric": "cosine"
}

# ============================================================
# Parameters
# ============================================================

output_dir = "approximation_ratio"
os.makedirs(output_dir, exist_ok=True)

k = 50
iterations = [0,1,2,3,4,5,6]

D = 512
iProbe = 3
qProbe = 1
top_m = 25
n_repeats = 8

seed = 42

# ============================================================
# Load data
# ============================================================

print("Loading data...")

data_file = dataset["bin_file"]

if data_file.endswith(".npy"):
    X = np.load(data_file)
elif data_file.endswith(".bin"):
    X = utils.mmap_bin(
        data_file,
        dataset["n"],
        dataset["d"]
    )
else:
    raise ValueError(data_file)

X = np.asarray(
    X,
    dtype=np.float32,
    order="C"
)

X /= np.linalg.norm(
    X,
    axis=1,
    keepdims=True
)

n = X.shape[0]

print("Shape :", X.shape)
print("Vector0 norm :", np.linalg.norm(X[0]))

# ============================================================
# Ground truth
# ============================================================

gt_indices = np.load(
    "PATH_TO_GT/word2vec_Cosine_k_100_indices.npy"
)

gt_indices = gt_indices[:, :k]

# ============================================================
# Recall
# ============================================================

def getAcc(exact, approx):

    n, k = np.shape(exact)

    result = 0

    for i in range(n):
        result += len(np.intersect1d(exact[i], approx[i])) / k

    return result / n

# ============================================================
# Helpers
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
# RPL
# ============================================================

print("\n========== RPL ==========")

rpl_result = {}
results = []

index = FalconnLite.FalconnLite(
    n,
    dataset["d"]
)

index.set_params(
    n_proj=D,
    iProbe=iProbe,
    top_m=top_m,
    qProbe=qProbe,
    distance="Cosine",
    verbose=True,
    seed=-1,
    n_threads=num_threads
)

index.centering = True

print("Generating RPL initial graph...")

build_start = time.time()

init_indices, distance_computation = index.approx_join(
    X,
    topK=k,
    n_repeats=n_repeats
)

build_time = time.time() - build_start

print(f"Initialization finished in {build_time:.3f}s")

for t in iterations:

    print("=" * 60)
    print(f"Iteration {t}")

    refine_start = time.time()

    nn_index = NNDescent(
        X,
        n_neighbors=k,
        random_state=seed,
        tree_init=False,
        init_graph=init_indices,
        metric="cosine",
        n_iters=t,
        n_jobs=num_threads
    )

    refinement_time = time.time() - refine_start

    knn_indices, knn_dist = nn_index.neighbor_graph

    knn_indices = knn_indices[:, :k]
    knn_dist = knn_dist[:, :k]

    recall = getAcc(
        gt_indices,
        knn_indices
    )

    total_time = build_time + refinement_time

    print(f"Recall@50 : {recall:.6f}")
    print(f"NNDescent : {refinement_time:.3f}s")


    # --------------------------------------------------------
    # Convert cosine distance -> L2 distance
    # --------------------------------------------------------

    knn_dist_l2 = np.sqrt(
        np.maximum(
            2.0 * knn_dist,
            0.0
        )
    ).astype(np.float32)

    rpl_result[t] = {
        "indices": knn_indices.copy(),
        "dist": knn_dist_l2
    }
    results.append({

        "Dataset":
            dataname,

        "Method":
            "RPL",

        "D":
            D,

        "iProbe":
            iProbe,

        "qProbe":
            qProbe,

        "top_m":
            top_m,

        "Construction time(s)":
            build_time,

        "NNDescent Time(s)":
            refinement_time,

        "Distance computation":
            distance_computation,

        "Total Time(s)":
            total_time,

        "NNDescent Iterations":
            t,

        "NNDescent Accuracy":
            recall

    })

    del nn_index, knn_indices, knn_dist,knn_dist_l2
    gc.collect()
# ============================================================
# Save
# ============================================================

pkl_file = os.path.join(
    output_dir,
    f"RPL_cosine_{dataname}.pkl"
)

csv_file = os.path.join(
    output_dir,
    f"RPL_cosine_{dataname}.csv"
)

save_graph(
    rpl_result,
    pkl_file
)

pd.DataFrame(results).to_csv(
    csv_file,
    index=False
)

print("\nSaved:")
print(pkl_file)
print(csv_file)

print_memory("After RPL")

del init_indices
del index
gc.collect()
