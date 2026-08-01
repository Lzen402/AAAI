import utils
import numpy as np
import timeit
from pynndescent import NNDescent

if __name__ == '__main__':

    path = "PATH_TO_DATASET/"

    n = 1000000
    d = 128
    bin_file = path + 'Sift_X_1000000_128.bin'
    X = utils.mmap_bin(bin_file, n, d)

    ## Cosine
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1
    X /= norms # X = np.array(X, copy=True)  # makes it writable
    # norms = np.linalg.norm(Q, axis=1, keepdims=True)
    # norms[norms == 0] = 1
    # Q /= norms # Q = np.array(Q, copy=True)  # makes it writable

    #-------------------------------------------------------------------
    savePath = "PATH_TO_GROUND_TRUTH/"
    n_threads = 32
    # k = 100
    # exact_kNN = utils.faissBF(X, X, k, n_threads)
    # exact_kNN = exact_kNN.astype(np.int32)
    # np.save(savePath + "Sift_Cosine_k_100_indices.npy", exact_kNN)    # shape: (n, k), dtype: int32

    exact_kNN = np.load(savePath + "Sift_Cosine_k_100_indices.npy")  # shape: (n, k), dtype: int32
    # exact_kNN = np.load(savePath + "Sift_Dot_k_100_indices.npy")  # shape: (n, k), dtype: int32

    k = 20
    exact_kNN = exact_kNN[: , 1:k+1]

    #-------------------------------------------------------------------
    import FalconnLite

    D = 2**10
    iProbe = 5
    top_m = 100 # k
    qProbe = 10
    dist = "Cosine"  # "Euclidean" or "Cosine"
    verbose = False
    seed = -1
    n_repeats = 1

    index = FalconnLite.FalconnLite(n, d)
    index.set_params(n_proj=D, iProbe=iProbe, qProbe=qProbe, distance=dist,verbose=verbose, n_threads=n_threads , seed=seed)

    #---------------------------------------------------
    # t1 = timeit.default_timer()
    # indices = index.bucket_sampling(X, topK=k)
    # print("\tSampling Time: {}".format(timeit.default_timer() - t1))
    # print("\tSampling Accuracy: ", utils.getAcc(exact_kNN, indices))

    #---------------------------------------------------
    # index.centering = False
    # t1 = timeit.default_timer()
    # indices = index.coll_counting(X, topK=k, n_repeats=n_repeats)
    # print("\tCollision counting: Time: {}".format(timeit.default_timer() - t1))
    # print("\tCollision counting: Accuracy: ", utils.getAcc(exact_kNN, indices))
    #
    # index.centering = True
    # t1 = timeit.default_timer()
    # indices = index.coll_counting(X, topK=k, n_repeats=n_repeats)
    # print("\tCollision counting: Time: {}".format(timeit.default_timer() - t1))
    # print("\tCollision counting: Accuracy: ", utils.getAcc(exact_kNN, indices))

    #---------------------------------------------------
    # index.centering = False
    # t1 = timeit.default_timer()
    # indices = index.dist_estimating(X, topK=k, n_repeats=n_repeats)
    # print("\tDistance estimating: Time: {}".format(timeit.default_timer() - t1))
    # print("\tDistance estimating: Accuracy: ", utils.getAcc(exact_kNN, indices))
    #
    # index.centering = True
    # t1 = timeit.default_timer()
    # indices = index.dist_estimating(X, topK=k, n_repeats=n_repeats)
    # print("\tDistance estimating: Time: {}".format(timeit.default_timer() - t1))
    # print("\tDistance estimating: Accuracy: ", utils.getAcc(exact_kNN, indices))

    #---------------------------------------------------
    index.centering = False
    t1 = timeit.default_timer()
    indices, distances = index.approx_kNN(X, topK=k, n_repeats=n_repeats)
    print("\tApproximate-kNN: Time: {}".format(timeit.default_timer() - t1))
    print("\tApproximate-kNN: Accuracy: ", utils.getAcc(exact_kNN, indices))

    index.centering = True
    t1 = timeit.default_timer()
    indices, distances = index.approx_kNN(X, topK=k, n_repeats=n_repeats)
    print("\tApproximate-kNN: Time: {}".format(timeit.default_timer() - t1))
    print("\tApproximate-kNN: Accuracy: ", utils.getAcc(exact_kNN, indices))
    #---------------------------------------------------

    # ---- Run NN-Descent, random graph ----
    # iters = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    iters = [5]
    seed = 42
    # n_iters = 10
    for t in iters:

        # Warmup njit
        # NNDescent(X, n_neighbors=k, random_state=42, tree_init=False,
        #           # init_graph=indices,
        #           metric="cosine", n_iters=1, n_jobs=n_threads)

        #---------------------------------------------------
        # t1 = timeit.default_timer()
        # knn_indices, _ = NNDescent(X, n_neighbors=k, random_state=seed, tree_init=False,
        #                            # init_graph=indices,
        #                            metric="cosine", n_iters=t, n_jobs=n_threads).neighbor_graph
        # build_time = timeit.default_timer() - t1
        # r = utils.getAcc(knn_indices, exact_kNN)
        #
        # print(f"Ran: Iterations={t:2d}  recall@{k}: {r:.4f}  "
        #     f"time={build_time:.4f}s")

        #---------------------------------------------------
        t1 = timeit.default_timer()
        # knn_indices, _ = NNDescent(X, n_neighbors=k, random_state=seed, tree_init=False,
        #                            init_graph=indices,
        #                            # init_dist=distances,
        #                            metric="cosine", n_iters=t, n_jobs=n_threads).neighbor_graph
        #
        # build_time = timeit.default_timer() - t1
        # r = utils.getAcc(knn_indices, exact_kNN)
        #
        # print(f"Fal: Iterations={t:2d}  recall@{k}: {r:.4f}  "
        #       f"time={build_time:.4f}s")

        #---------------------------------------------------
        # RPT
        # # Warmup njit
        # # NNDescent(X, n_neighbors=k, random_state=42, tree_init=False,
        # #           # init_graph=indices,
        # #           metric="cosine", n_iters=1, n_jobs=n_threads)
        #
        # n_trees = 4
        # leafSize = int(k / n_trees)
        # leafSize = 50
        # t1 = timeit.default_timer()
        # knn_indices, _ = NNDescent(X, n_neighbors=k, random_state=seed,
        #                            n_trees=n_trees,          # <-- number of RP trees (you choose)
        #                            leaf_size=leafSize,        # good rule: ≈ n_neighbors
        #                            metric="cosine", n_iters=t, n_jobs=n_threads).neighbor_graph
        #
        # build_time = timeit.default_timer() - t1
        # r = utils.getAcc(knn_indices, exact_kNN)
        #
        # print(f"RPT: Iterations={t:2d}  recall@{k}: {r:.4f}  "
        #       f"time={build_time:.4f}s")