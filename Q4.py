import scipy.io
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm, trange
from enum import Enum
import optuna
import h5py
from numpy.lib.stride_tricks import sliding_window_view


file = h5py.File('./data/assignmentImageDenoising_chestCT.mat', 'r')
data = np.array(file['imageChestCT'])

print(data.shape)

K = 64

patches = sliding_window_view(data, (8, 8)).reshape(-1, 8, 8)
print(np.where(np.var(patches, axis=(1,2))>1000)[0].shape)
# There are 253415 non-zero variance patches
# There are 227064 patches with variance > 20
# There are 188515 patches with variance > 40
# There are 176038 patches with variance > 60
# There are 168059 patches with variance > 80

def update_atoms(patches, D, sparse_codes):
    print(patches.shape, D.shape, sparse_codes.shape)
    ZZt = sparse_codes @ sparse_codes.T
    D = patches.T @ sparse_codes.T @ np.linalg.pinv(ZZt + 1e-6 * np.eye(K))
    D /= np.linalg.norm(D, axis=0, keepdims=True)+1e-10
    return D

def proximal_gradient_descent(D, patches, p, sparsity_lambda, num_iterations=100):
    # if p==2:
    #     # Closed form solution for L2 sparsity
    #     n_atoms, n_samples = D.shape[1], patches.shape[0]
    #     Z = np.linalg.inv(D.T @ D + sparsity_lambda * np.eye(n_atoms)) @ D.T @ patches.T
    #     return Z
    n_atoms, n_samples = D.shape[1], patches.shape[0]
    Z = np.zeros((n_atoms, n_samples))

    L = np.linalg.norm(D.T @ D, 2)
    step_size = 1 / L
    for i in range(num_iterations):
        gradient = D.T @ (D @ Z - patches.T)
        Z -= step_size * gradient
        weights = (np.abs(Z)+1e-8)**(p-1)
        weights_threshold = step_size * sparsity_lambda * weights
        Z = np.sign(Z) * np.maximum(np.abs(Z) - weights_threshold, 0)
    
    return Z

def dictionary_learning(patches, K, p=2, sparsity_lambda=0.1, num_iterations=10):
    n_features = patches.shape[1] * patches.shape[2]
    D = np.random.randn(n_features, K)
    D /= np.linalg.norm(D, axis=0, keepdims=True)+1e-10

    patches_reshaped = patches.reshape(patches.shape[0], -1)

    for i in range(num_iterations):
        Z = proximal_gradient_descent(D, patches_reshaped, p, sparsity_lambda, num_iterations=50)
        D = update_atoms(patches_reshaped, D, Z)
        reconstructions = (D @ Z).T.reshape(-1, patches.shape[1], patches.shape[2])
        error = np.mean((patches - reconstructions)**2)
        print(f"Iteration {i+1}/{num_iterations}, Reconstruction Error: {error:.6f}")
    
    return D

patches_to_use = patches[np.where(np.var(patches, axis=(1,2))>80)[0]]
D_learned = dictionary_learning(patches_to_use, K, p=0.8, sparsity_lambda=0.5, num_iterations=20)