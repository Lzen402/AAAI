import numpy as np
import faiss
import utils

path = "PATH_TO_DATA/Glove_X_1183514_200.bin"
save_prefix = "PATH_TO_DATA/Glove_l2_k_100"
k = 100

print("Loading BIN …")
# 根据 Glove 数据集大小读取
n = 1183514
d = 200
X = utils.mmap_bin(path, n, d)

print("Embedding shape =", X.shape)

# ====== Exact KNN ======
print("Computing exact L2 KNN ...")
index = faiss.IndexFlatL2(d)  # 使用 L2 距离
index.add(X)                  # 构建索引

distances, indices = index.search(X, k)

# ====== Save Results ======
print("Saving ...")
np.save(f"{save_prefix}_distances.npy", distances)
np.save(f"{save_prefix}_indices.npy", indices)

print("Done.")
