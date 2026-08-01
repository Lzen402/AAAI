import numpy as np
import faiss
import h5py

path = "PATH_TO_DATA/agnews-mxbai-1024-euclidean.hdf5"
save_prefix = "PATH_TO_DATA/agnews_l2_k_100"
k = 100

print("Loading HDF5 …")
with h5py.File(path, "r") as f:
    X = f["train"][:]     # ← embedding 主数据
print("Embedding shape =", X.shape)

n, d = X.shape

print("Computing exact L2 KNN ...")
index = faiss.IndexFlatL2(d)
index.add(X)

distances, indices = index.search(X, k)

print("Saving ...")
np.save(f"{save_prefix}_indices.npy", indices)
np.save(f"{save_prefix}_distances.npy", distances)

print("Done.")
