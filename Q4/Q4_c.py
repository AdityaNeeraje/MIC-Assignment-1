import scipy.io
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm, trange
from enum import Enum
import optuna
import h5py
from numpy.lib.stride_tricks import sliding_window_view


file = h5py.File('../data/assignmentImageDenoising_chestCT.mat', 'r')
data = np.array(file['imageChestCT'])

minimum = np.min(data)
maximum = np.max(data)
data = (data.astype(np.float32)-minimum) / (maximum - minimum)

K = 64

patches = sliding_window_view(data, (8, 8)).reshape(-1, 8, 8)
orig_patches = patches.copy()
# print(np.where(np.var(patches, axis=(1,2))>1000)[0].shape)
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

reconstruction_errors = []
def proximal_gradient_descent(D, patches, p, sparsity_lambda, num_iterations=100):
    global reconstruction_errors
    num_iterations = 70
    # if p==2:
    #     # Closed form solution for L2 sparsity
    #     n_atoms, n_samples = D.shape[1], patches.shape[0]
    #     Z = np.linalg.inv(D.T @ D + sparsity_lambda * np.eye(n_atoms)) @ D.T @ patches.T
    #     return Z
    n_atoms, n_samples = D.shape[1], patches.shape[0]
    Z = np.zeros((n_atoms, n_samples))

    L = np.linalg.norm(D.T @ D, 2)
    step_size = 1 / max(L, 1e-6)
    for i in range(num_iterations):
        reconstruction_error = D @ Z - patches.T
        print(np.sqrt(np.mean(reconstruction_error**2))/np.sqrt(np.mean(patches**2)))
        reconstruction_errors.append(np.sqrt(np.mean(reconstruction_error**2))/np.sqrt(np.mean(patches**2)))
        gradient = D.T @ reconstruction_error
        Z -= step_size * gradient
        weights = p*(np.abs(Z)+1e-8)**(p-1)
        weights_threshold = step_size * sparsity_lambda * weights
        Z = np.sign(Z) * np.maximum(np.abs(Z) - weights_threshold, 0)
    
    return Z

def rrmse(original_patches, D, p, sparsity_lambda):
    reconstructions = (D @ proximal_gradient_descent(D, original_patches, p=p, sparsity_lambda=sparsity_lambda, num_iterations=50)).T
    error = np.sqrt(np.mean((original_patches - reconstructions)**2)) / np.sqrt(np.mean(original_patches**2))
    reconstructed_image = merge_reconstructed_patches(reconstructions.reshape(-1, 8, 8))
    error2 = np.sqrt(np.mean((data - reconstructed_image)**2)) / np.sqrt(np.mean(data**2))
    return error, error2

p_arg = None
sparsity_lambda_arg = None
i_arg = None

def merge_reconstructed_patches(reconstructed_patches, image_shape=(512, 512), patch_size=(8, 8)):
    global p_arg, sparsity_lambda_arg, i_arg
    height, width = image_shape
    patch_h, patch_w = patch_size
    n_rows = height - patch_h + 1
    n_cols = width - patch_w + 1

    patches_grid = reconstructed_patches.reshape(n_rows, n_cols, patch_h, patch_w)
    reconstructed = np.zeros(image_shape)
    counts = np.zeros(image_shape)
    for i in range(patch_h):
        for j in range(patch_w):
            reconstructed[i:i+n_rows, j:j+n_cols] += patches_grid[:, :, i, j]
            counts[i:i+n_rows, j:j+n_cols] += 1
    img = reconstructed / counts
    # plt.imshow(img, cmap='gray')
    # # plt.title(f"Reconstructed Image at Iter {i_arg+1}, p={p_arg}, lambda={sparsity_lambda_arg}")
    # plt.axis('off')
    # plt.savefig(f'reconstructed_iter{i_arg+1}_p{p_arg}_lambda{sparsity_lambda_arg}.png')
    # plt.close()
    return img
    # reconstructed_image = np.zeros(image_shape)
    # weight_image = np.zeros(image_shape)

    # patch_idx = 0
    # for i in range(0, image_shape[0] - patch_size[0] + 1):
    #     for j in range(0, image_shape[1] - patch_size[1] + 1):
    #         reconstructed_image[i:i+patch_size[0], j:j+patch_size[1]] += reconstructed_patches[patch_idx].reshape(patch_size)
    #         weight_image[i:i+patch_size[0], j:j+patch_size[1]] += 1
    #         patch_idx += 1

    # return reconstructed_image / (weight_image + 1e-10)

recon_errors = []

def dictionary_learning(patches_to_use, K, p=2, sparsity_lambda=0.1, num_iterations=10):
    global patches, recon_errors
    global p_arg, sparsity_lambda_arg, i_arg
    p_arg = p
    sparsity_lambda_arg = sparsity_lambda
    n_features = patches.shape[1]
    np.random.seed(42)
    D = np.random.randn(n_features, K)
    D /= np.linalg.norm(D, axis=0, keepdims=True)+1e-10


    for i in range(num_iterations):
        i_arg = i
        Z = proximal_gradient_descent(D, patches_to_use, p, sparsity_lambda, num_iterations=50)
        D = update_atoms(patches_to_use, D, Z)
        reconstructions = (D @ Z)
        recon_errors.append(np.sqrt(np.mean((patches_to_use - reconstructions.T)**2))/np.sqrt(np.mean(patches_to_use**2)))  
        # print(f"Iteration {i+1}, Reconstruction Error: {np.sqrt(np.mean((patches_to_use - reconstructions.T)**2))/np.sqrt(np.mean(patches_to_use**2)):.6f}")
        # error, error2 = rrmse(patches, D, p, sparsity_lambda)
        # print(f"Iteration {i+1}/{num_iterations}, Reconstruction Error: {error:.6f}, Image Reconstruction Error: {error2:.6f}")
        # if i%5==1:

    return D

patches_to_use = patches[np.where(np.var(patches, axis=(1,2))>0.0510152)[0]]
patches_to_use = patches_to_use.reshape(patches_to_use.shape[0], -1)
patches = patches.reshape(patches.shape[0], -1)

import sys
try:
    p = float(sys.argv[1])
except:
    p = 0.8

noisier_data = data + np.random.normal(0, 0.10, data.shape) 
# noisier_data = data
# plt.imshow(noisier_data, cmap='gray')
# # plt.title(f'Noisy Image (p={p}, lambda=0.1)')
# plt.axis('off')
# plt.savefig(f'noisy_image_p{p}_lambda0.1_unclipped.png', bbox_inches='tight', pad_inches=0)
# plt.close()
# exit()
# noisier_data = np.clip(noisier_data, 0, 1.0)
noisier_patches = sliding_window_view(noisier_data, (8, 8)).reshape(-1, 8, 8)
noisier_patches = noisier_patches.reshape(noisier_patches.shape[0], -1)

# D_learned = np.load(f'dictionary_p{p}_lambda0.5.npz')['D']
# r_learned = proximal_gradient_descent(D_learned, noisier_patches, p=p, sparsity_lambda=0.5, num_iterations=50)
# reconstructed_noisy = merge_reconstructed_patches((D_learned @ r_learned).T.reshape(-1, 8, 8))

# print(f"RRMSE on Noisy Image with Learned Dictionary (p={p}, lambda=0.5): {np.sqrt(np.mean((noisier_data - reconstructed_noisy)**2)) / np.sqrt(np.mean(noisier_data**2)):.6f}")

D_learned = np.load(f'dictionary_p{p}_lambda0.1.npz')['D']
r_learned = proximal_gradient_descent(D_learned, noisier_patches, p=p, sparsity_lambda=0.1, num_iterations=50)
reconstructed_noisy = merge_reconstructed_patches((D_learned @ r_learned).T.reshape(-1, 8, 8))

print(f"RRMSE on Noisy Image with Learned Dictionary (p={p}, lambda=0.1): {np.sqrt(np.mean((noisier_data - reconstructed_noisy)**2)) / np.sqrt(np.mean(noisier_data**2)):.6f}")
print(f"RRMSE on Noisy Image with Learned Dictionary (p={p}, lambda=0.1): {np.sqrt(np.mean((data - reconstructed_noisy)**2)) / np.sqrt(np.mean(data**2)):.6f}")
print(f"RRMSE on Noisy Image with Learned Dictionary (p={p}, lambda=0.1): {np.sqrt(np.mean((data - noisier_data)**2)) / np.sqrt(np.mean(data**2)):.6f}")
    
plt.plot(reconstruction_errors)
plt.xlabel('Iteration')
plt.ylabel('Reconstruction Error')
plt.title(f'Reconstruction Error over Iterations during Coefficient Computation (p={p}, lambda=0.1)')
plt.savefig(f'coefficient_reconstruction_error_p{p}_lambda0.1.png')
plt.close()

plt.imshow(reconstructed_noisy, cmap='gray')
# plt.title(f'Reconstructed Noisy Image using Learned Dictionary (p={p}, lambda=0.1)')
plt.axis('off')
plt.savefig(f'reconstructed_noisy_p{p}_lambda0.1.png', bbox_inches='tight', pad_inches=0)
plt.close()

plt.imshow(noisier_data, cmap='gray')
# plt.title(f'Noisy Image (p={p}, lambda=0.1)')
plt.axis('off')
plt.savefig(f'noisy_image_p{p}_lambda0.1.png', bbox_inches='tight', pad_inches=0)
plt.close()

plt.imshow(data, cmap='gray')
plt.axis('off')
# plt.title(f'Original Image (p={p}, lambda=0.1)')
plt.savefig(f'original_image_p{p}_lambda0.1.png', bbox_inches='tight', pad_inches=0)
plt.close()

# import optuna
# study = optuna.create_study(direction='minimize', study_name=f'sparsity_optimization_{p}', storage='sqlite:///sparsity_optimization.db', load_if_exists=True)

# def objective(trial):
#     sparsity_lambda = trial.suggest_float('sparsity_lambda', 0.01, 5.0, log=True)
#     D_learned = dictionary_learning(patches_to_use, K, p=p, sparsity_lambda=sparsity_lambda, num_iterations=10)
#     _, error = rrmse(patches, D_learned, p, sparsity_lambda)
#     return error

# D_learned = dictionary_learning(patches_to_use, K, p=p, sparsity_lambda=0.1, num_iterations=10)
# np.savez(f'dictionary_p{p}_lambda0.1.npz', D=D_learned)
# D_learned = dictionary_learning(patches_to_use, K, p=p, sparsity_lambda=0.5, num_iterations=10)
# np.savez(f'dictionary_p{p}_lambda0.5.npz', D=D_learned)
