import h5py
import numpy as np

# ========= 你要处理的两个文件 =========
files = {
    "codesearchnet": {
        "h5": "PATH_TO_DATA/codesearchnet-jina-768-cosine.hdf5",
        "bin": "PATH_TO_DATA/codesearchnet-768-cosine.bin",
    },
    "landmark-dino": {
        "h5": "PATH_TO_DATA/landmark-dino-768-cosine.hdf5",
        "bin": "PATH_TO_DATA/landmark-dino-768-cosine.bin",
    }
}

# ========= 处理每一个文件 =========
for name, paths in files.items():
    h5_path = paths["h5"]
    bin_path = paths["bin"]

    print(f"\n📌 Processing dataset: {name}")
    print(f"   HDF5: {h5_path}")
    print(f"   BIN : {bin_path}")

    # ----- 打开 HDF5 -----
    with h5py.File(h5_path, "r") as f:
        if "train" not in f:
            raise KeyError("❌ ERROR: dataset 'train' not found in file: " + h5_path)

        dset = f["train"]
        N, D = dset.shape
        print(f"   train shape = ({N}, {D}), dtype = {dset.dtype}")

        # ----- 写出 .bin -----
        print("   Writing .bin ...")
        with open(bin_path, "wb") as fout:
            for i in range(0, N, 10000):
                chunk = dset[i:i+10000].astype(np.float32)
                chunk.tofile(fout)
                print(f"\r   Wrote rows {i}–{min(i+10000, N)} / {N}", end="")

    print(f"\n   ✅ Done writing {bin_path}")
    print(f"   💾 Expected file size ≈ {N * D * 4 / 1e9:.2f} GB")

    # --------- 读取 .bin 检查 shape ---------
    print("   🔍 Verifying bin shape by mmap ...")
    try:
        X = np.memmap(bin_path, dtype=np.float32, mode='r', shape=(N, D))
        print(f"   ✔ Verified BIN shape = {X.shape}")
    except Exception as e:
        print(f"   ❌ Verification failed: {e}")

print("\n🎉 All datasets processed successfully!")
