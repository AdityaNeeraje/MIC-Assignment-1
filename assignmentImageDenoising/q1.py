import matplotlib as mpl
from matplotlib.pylab import i0
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.special import i0, i1
from scipy.ndimage import median_filter
import os
from enum import Enum
import h5py
# with h5py.File('your_image_v73.mat', 'r') as f:
#     # MATLAB stores arrays in (cha_image):
    # return np.sqrt((np.sum((np.nnels, width, height) or similar transposed orders
#     img = np.array(f['image_variable_name']).transpose()
data = {}
data_dir = './data'
for filename in os.listdir(data_dir):
    file_path = os.path.join(data_dir, filename)
    try:
        data[filename] = scipy.io.loadmat(file_path)
        print(f"Loaded {filename} using scipy.io.loadmat")
    except:
        try:
            with h5py.File(file_path, 'r') as f:
                img_key = list(f.keys())[0]
                data[filename] = np.array(f[img_key]).T
            print(f"Loaded {filename} using h5py")
        except Exception:
            continue
print("Image keys:", list(data.keys()))

data1 = data['assignmentImageDenoising_phantom.mat']
print(data1.keys())
img_noisy = data1['imageNoisy']
img_noiseless = data1['imageNoiseless']
print(f"img_noisy shape: {img_noisy.shape}, img_noiseless shape: {img_noiseless.shape}")


class MRFPriorType(Enum):
    QUADRATIC = 1
    HUBER = 2
    LOGARITHMIC = 3

class NoisePriorType(Enum):
    GAUSSIAN = 1
    RICIAN = 2
ALPHA = 1
SIGMA = 1
STEP = 0.004


def rrmse(true_image, predicted_image):
    return np.sqrt((np.sum((np.abs(true_image) - np.abs(predicted_image))**2))/(np.sum(np.abs(true_image)**2)))

def prior_1(current_image):
    return current_image**2, 2*current_image    

def prior_2(current_image, gamma=0.1):
    abs_current_image = np.abs(current_image)
    return np.where(abs_current_image < gamma, 0.5 * (abs_current_image**2), gamma*(abs_current_image - 0.5 * gamma)), np.where(abs_current_image < gamma, abs_current_image, gamma)*np.sign(current_image)

def prior_3(current_image, gamma=0.1):
    abs_current_image = np.abs(current_image)
    return abs_current_image*gamma-gamma**2*np.log(1 + abs_current_image/gamma), (gamma-gamma**2/(gamma + abs_current_image))*np.sign(current_image)

def apply_prior(x, prior_type, alpha=ALPHA, gamma=0.1):
    shifts = [
        np.roll(x,  1, axis=0),
        np.roll(x, -1, axis=0),
        np.roll(x,  1, axis=1),
        np.roll(x, -1, axis=1)
    ]

    prior = np.zeros_like(x)
    grad  = np.zeros_like(x)

    for xj in shifts:
        diff_ij = x - xj
        diff_ji = xj - x

        if prior_type == MRFPriorType.QUADRATIC:
            gij, gprime_ij = prior_1(diff_ij)
            _,  gprime_ji  = prior_1(diff_ji)

        elif prior_type == MRFPriorType.HUBER:
            gij, gprime_ij = prior_2(diff_ij, gamma)
            _,  gprime_ji  = prior_2(diff_ji, gamma)

        elif prior_type == MRFPriorType.LOGARITHMIC:
            gij, gprime_ij = prior_3(diff_ij, gamma)
            _,  gprime_ji  = prior_3(diff_ji, gamma)
        prior += gij
        grad  += gprime_ij - gprime_ji
    prior = -alpha * prior
    prior_derivative = -alpha * grad

    return prior, prior_derivative

def apply_noise_prior(current_image, orig_image, noise_prior_type, alpha=ALPHA, sigma=SIGMA):
    if noise_prior_type == NoisePriorType.GAUSSIAN:
        noise_prior = -0.5 * (current_image - orig_image)**2
        noise_prior = noise_prior*(1-alpha)
        noise_derivative = (1-alpha) * (orig_image - current_image) 
    elif noise_prior_type == NoisePriorType.RICIAN:
        ratio = (orig_image * current_image) / (sigma**2 + 1e-12)
        noise_prior = - (orig_image**2 + current_image**2) / (2 * sigma**2) + np.log(i0(ratio) + 1e-12)
        noise_prior *= (1-alpha)
        ratio = np.clip(ratio, 0, 700)
        noise_derivative = (1-alpha) * (-current_image / (sigma**2) + orig_image / (sigma**2) * (i1(ratio) / (i0(ratio) + 1e-12)))
        return noise_prior, noise_derivative
    return noise_prior, noise_derivative



def calc_posterior_denoised(current_image, orig_image, mrp_prior_type, noise_prior_type, alpha=ALPHA, sigma=SIGMA):
    prior, prior_derivative = apply_prior(current_image, mrp_prior_type, alpha)
    noise_prior, noise_derivative = apply_noise_prior(current_image, orig_image, noise_prior_type, alpha, sigma)
    posterior = prior + noise_prior
    posterior_derivative = prior_derivative + noise_derivative
    return posterior, posterior_derivative



def denoise_image(orig_image, mrp_prior_type, noise_prior_type, alpha=ALPHA, sigma=SIGMA, step_size=STEP, num_iterations=100):
    current_image = orig_image.copy()
    for i in range(num_iterations):
        posterior, posterior_derivative = calc_posterior_denoised(current_image, orig_image, mrp_prior_type, noise_prior_type, alpha, sigma)
        current_image += step_size * posterior_derivative
        if (i+1) % 10 == 0:
            print(f"Iteration {i+1}/{num_iterations}, RRMSE: {rrmse(img_noiseless, current_image)}")
    return current_image


priors = [MRFPriorType.QUADRATIC, MRFPriorType.HUBER, MRFPriorType.LOGARITHMIC]
noise_types = [NoisePriorType.GAUSSIAN, NoisePriorType.RICIAN]

output_dir = './denoised_results_sigma0.1_1'
os.makedirs(output_dir, exist_ok=True)
import itertools

sigmas = [0.1,1]
alphas = np.arange(0.1, 1.1, 0.1)
best_results = {}
for mrp, noise in itertools.product(priors, noise_types):
    # continue
    print(f"\n=== Denoising with {mrp.name} prior and {noise.name} noise prior ===")

    for alpha,sigma in itertools.product(alphas,sigmas):
        step = 0.004
        denoised_image = denoise_image(
            img_noisy,
            mrp_prior_type=mrp,
            noise_prior_type=noise,
            alpha=alpha,
            sigma=sigma,
            step_size=step,
            num_iterations=1000
        )
        rrmse_value = rrmse(img_noiseless, denoised_image)
        print(f"alpha={alpha}, sigma={sigma}, step={step} -> RRMSE={rrmse_value:.6f}")

        key = (mrp, noise)
        if key not in best_results or rrmse_value < best_results[key][0]:
            best_results[key] = (rrmse_value, denoised_image.copy(), {'alpha': alpha, 'sigma': sigma, 'step': step})
for key, (rrmse_val, best_img, params) in best_results.items():
    mrp, noise = key
    save_name = f"best_denoised_{mrp.name}_{noise.name}.png"
    save_path = os.path.join(output_dir, save_name)
    plt.figure(figsize=(15,5))
    plt.subplot(1,3,1)
    plt.title("Noisy Image")
    plt.imshow(img_noisy, cmap='gray') 
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.title(f"Best Denoised ({mrp.name}, {noise.name})\nRRMSE={rrmse_val:.6f}\n{params}")
    plt.imshow(best_img, cmap='gray')
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.title("Noiseless Image")
    plt.imshow(img_noiseless, cmap='gray')
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()

# sigma = 0.0106
# step = 0.001
# denoised_image = denoise_image(
#     img_noisy,
#     mrp_prior_type=MRFPriorType.HUBER,
#     noise_prior_type=NoisePriorType.RICIAN,
#     alpha=0.66,
#     sigma=sigma,
#     step_size=step,
#     num_iterations=1000
# )
# rrmse_value = rrmse(img_noiseless, denoised_image)
# print(f"alpha={0.66}, sigma={sigma}, step={step} -> RRMSE={rrmse_value:.6f}")
# print(mrp.name, noise.name)
# mrp,noise = MRFPriorType.HUBER, NoisePriorType.RICIAN
# save_name = f"{mrp.name}_{noise.name}.png"
# save_path = os.path.join('.', save_name)
# plt.figure(figsize=(15,5))
# plt.subplot(1,3,1)
# plt.title("Noisy Image")
# plt.imshow(img_noisy, cmap='gray') 
# plt.axis('off')

# plt.subplot(1,3,2)
# plt.title(f"Best Denoised ({mrp.name}, {noise.name})\nRRMSE={rrmse_value:.6f}")
# plt.imshow(denoised_image, cmap='gray')
# plt.axis('off')

# plt.subplot(1,3,3)
# plt.title("Noiseless Image")
# plt.imshow(img_noiseless, cmap='gray')
# plt.axis('off')
# plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
# plt.close()