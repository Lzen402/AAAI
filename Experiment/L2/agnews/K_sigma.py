import numpy as np
import h5py
import faiss

# =================== 数据集路径 ===================
path = "PATH_TO_DATA/agnews-mxbai-1024-euclidean.hdf5"

print("Loading HDF5 …")
with h5py.File(path, "r") as f:
    X = f["train"][:]     # ← 主数据
print("Embedding shape =", X.shape)

n, d = X.shape

# =================== 参数 ===================
n_sample = min(3000, n)
k = 30  # 用最近 30 个邻居来估计局部尺度
rng = np.random.default_rng(42)

print(f"\nSampling {n_sample} points ...")

sample_idx = rng.choice(n, size=n_sample, replace=False)

# =================== 创建 Faiss Index，计算精确L2最近邻 ===================
print("Computing exact KNN distances...")
index = faiss.IndexFlatL2(d)
index.add(X)

distances, _ = index.search(X[sample_idx], k)  # shape: (3000, k)

# 注意：distances 为 L2^2，需要开根号
dists = np.sqrt(distances[:, 1:])  # 跳过 self 距离(第一个是0)

# 展开成一维数组
all_dists = dists.reshape(-1)

print("Collected neighbor distances:", all_dists.shape)

# =================== 统计量 ===================
d_med = np.median(all_dists)
d_p10 = np.percentile(all_dists, 10)
d_p25 = np.percentile(all_dists, 25)
d_p75 = np.percentile(all_dists, 75)

print("\nDistance Statistics:")
print(f"  median = {d_med:.4f}")
print(f"  10%    = {d_p10:.4f}")
print(f"  25%    = {d_p25:.4f}")
print(f"  75%    = {d_p75:.4f}")

# =================== 计算建议 ker_sigma ===================
sigma_med = d_med
sigma_local = d_p10
sigma_very_local = d_p10 / 1.5

print("\nSuggested ker_sigma values:")
print(f"  σ = median       ≈ {sigma_med:.4f}")
print(f"  σ = 10% quantile ≈ {sigma_local:.4f}")
print(f"  σ = q10 / 1.5    ≈ {sigma_very_local:.4f}")
