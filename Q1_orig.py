import scipy.io
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm, trange
from scipy.special import i0, i1
from enum import Enum
import optuna

data = scipy.io.loadmat('./data/assignmentImageDenoising_phantom.mat')
print(data.keys())

img_noisy = data['imageNoisy']
img_noiseless = data['imageNoiseless']

class MRFPriorType(Enum):
    QUADRATIC = 1
    HUBER = 2
    LOGARITHMIC = 3

class NoisePriorType(Enum):
    GAUSSIAN = 1
    RICIAN = 2

class NoisePriorType(Enum):
    GAUSSIAN = 1
    RICIAN = 2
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

def apply_prior(orig_image, prior_type, alpha=1, gamma=0.1):
    shifteds = np.stack([np.roll(orig_image, 1, axis=0), np.roll(orig_image, -1, axis=0),
                np.roll(orig_image, 1, axis=1), np.roll(orig_image, -1, axis=1)], axis=0)
    ### NOTE to myself: keep track of which direction corresponds to gradient ascent
    shifteds = orig_image[np.newaxis, :, :] - shifteds
    ### NOTE that all prior functions assume abs has not been called
    if prior_type == MRFPriorType.QUADRATIC:
        # Quadratic Prior
        shifteds, derivative = prior_1(shifteds)
    elif prior_type == MRFPriorType.HUBER:
        # Discontinuity-adaptive Huber Prior
        shifteds, derivative = prior_2(shifteds, gamma=gamma)
    else:
        # Discontinuity-adaptive function
        shifteds, derivative = prior_3(shifteds, gamma=gamma)
    # shifteds = shifteds**2
    prior = -np.sum(shifteds, axis=0)*alpha
    prior_derivative = -alpha * np.sum(derivative, axis=0)
    return prior, prior_derivative

sigma_for_rician = 0.2

def apply_noise_prior(current_image, orig_image, noise_prior_type, alpha=1):
    global sigma_for_rician
    if noise_prior_type == NoisePriorType.GAUSSIAN:
        noise_prior = -0.5 * (current_image - orig_image)**2
        noise_prior = noise_prior*alpha
        noise_derivative = alpha * (orig_image - current_image)
    elif noise_prior_type == NoisePriorType.RICIAN:
        # sigma2 = estimate_sigma2_rician(orig_image)
        sigma = sigma_for_rician
        ratio = (orig_image * current_image) / (sigma**2 + 1e-12)
        ratio = np.clip(ratio, 0, 700)
        noise_prior = - (current_image**2) / (2 * sigma**2) + np.log(i0(ratio) + 1e-12)
        noise_prior *= alpha
        noise_derivative = alpha * (-current_image / (sigma**2) + orig_image / (sigma**2) * (i1(ratio) / (i0(ratio) + 1e-12)))
    return noise_prior, noise_derivative

# def lr_schedule(initial_lr, num_iterations)

def denoise_image(img_noisy, prior_type, noise_prior_type=NoisePriorType.GAUSSIAN, num_iterations=500, lr=0.02, alpha=0.5, gamma=0.1):
    orig_image = img_noisy.copy()
    current_image = img_noisy.copy()
    prev_log_posterior = -np.inf
    prior, prior_derivative = apply_prior(current_image, prior_type, alpha=1-alpha, gamma=gamma)
    noise_prior, noise_derivative = apply_noise_prior(current_image, orig_image, noise_prior_type, alpha=alpha)
    prev_log_posterior = np.sum(prior) + np.sum(noise_prior)
    posterior_derivative = prior_derivative + noise_derivative
    grad_squared_sum = posterior_derivative**2
    monotonic_increase = True
    for i in range(num_iterations):
        adaptive_lr = lr / (1 + 0.01*i)
        # adaptive_lr = lr / (1e-6 + np.sqrt(grad_squared_sum))
        current_image += adaptive_lr * posterior_derivative
        if i > -1:
            rrmse_value = rrmse(img_noiseless, current_image)
            # print(f"Iteration {i+1}/{num_iterations}, RRMSE: {rrmse_value:.12f}")
        prior, prior_derivative = apply_prior(current_image, prior_type, alpha=1-alpha, gamma=gamma)
        noise_prior, noise_derivative = apply_noise_prior(current_image, orig_image, NoisePriorType.GAUSSIAN, alpha=alpha)
        posterior_derivative = prior_derivative + noise_derivative
        grad_squared_sum += posterior_derivative**2
        log_posterior = np.sum(prior) + np.sum(noise_prior)
        if log_posterior - prev_log_posterior < -1e-5:
            print(i, log_posterior, prev_log_posterior)
            monotonic_increase = False
        prev_log_posterior = log_posterior
    return current_image, rrmse(img_noiseless, current_image)

def objective(trial):
    global sigma_for_rician
    prior_type = MRFPriorType.LOGARITHMIC
    num_iterations = trial.suggest_int("num_iterations", 100, 400)
    lr = trial.suggest_float("lr", 0.01, 0.02, log=True)
    sigma = trial.suggest_float("sigma", 0.01, 0.02, log=True)
    sigma_for_rician = sigma
    alpha = trial.suggest_float("alpha", 0.01, 0.9, log=True)
    gamma = trial.suggest_float("gamma", 0.01, 0.2, log=True)
    _, rrmse_value = denoise_image(img_noisy, prior_type=prior_type, noise_prior_type=NoisePriorType.RICIAN, num_iterations=num_iterations, lr=lr, alpha=alpha, gamma=gamma)
    return rrmse_value

# sigma_for_rician = 0.018
# _, cost = denoise_image(img_noisy, prior_type=MRFPriorType.HUBER, noise_prior_type=NoisePriorType.RICIAN, num_iterations=200, lr=0.01, alpha=0.5)
# print(cost)
### NOTE For Huber prior, optimal found was lr=0.01, alpha=0.65
### NOTE For Logarithmic prior, optimal found was lr=0.01, alpha=0.59
### For Huber and Rician noise prior, look at sigma = 0.018, alpha = 0.5, rrmse 0.167833399072

### NOTE I am getting rrmse of around 0.146 with 100 iterations, lr = 0.02, alpha = 0.387, gamma = 0.11, sigma = 0.017

study = optuna.create_study(direction="minimize", study_name="denoising_hyperparameter_optimization_rician_log", load_if_exists=True, storage="sqlite:///denoising_hyperparameter_optimization_rician_log.db")
if len(study.trials) == 0:
    study.enqueue_trial({"alpha": 0.5, "sigma": 0.01, "num_iterations": 200, "gamma": 0.1, "lr": 0.01})
study.optimize(objective, n_trials=1000)


# sigma_for_rician = 0.01
# final_image, cost = denoise_image(img_noisy, prior_type=MRFPriorType.HUBER, noise_prior_type=NoisePriorType.RICIAN, num_iterations=1000, lr=0.01, alpha=0.35)
# print(cost)
# plt.imshow(final_image, cmap='gray')
# plt.title('Denoised Image with Huber Prior (alpha=0.66, sigma=0.0106)')
# plt.axis('off')
# plt.savefig('denoised_image_huber_prior_rician_alpha_0.66_sigma_0.0106.png', bbox_inches='tight', pad_inches=0)
# print(f
# plt.imshow(final_image, cmap='gray')  
# plt.title('Denoised Image with Huber Prior (alpha=0.65)')
# plt.axis('off')
# # plt.savefig('denoised_image_huber_prior_alpha_0.65.png', bbox_inches='tight', pad_inches=0)
# print(f"Final RRMSE with Huber Prior (alpha=0.65): {cost}")

### NOTE Run here
# print(np.var(img_noisy[np.where(img_noiseless==0)]))
# sigma_for_rician = 0.01
# costs = []
# for sigma in tqdm(np.linspace(0.01, 0.02, 100)):
#     sigma_for_rician = sigma
#     final_image, cost = denoise_image(img_noisy, prior_type=MRFPriorType.LOGARITHMIC, noise_prior_type=NoisePriorType.RICIAN, num_iterations=200, lr=0.01, alpha=0.5)
#     print(f"Sigma: {sigma}")
#     print(f"RRMSE: {cost}")
#     costs.append(cost)

# with open('rrmse_vs_alpha_gaussian.txt', 'w') as f:
#     for alpha, cost in zip(np.linspace(0.0, 1.0, 1000), costs):
#         f.write(f"{alpha}\t{cost}\n")
# plt.plot(np.linspace(0.0, 1.0, 1000), costs)
# plt.xlabel('Alpha')
# plt.ylabel('RRMSE')
# plt.title('RRMSE vs Alpha')
# plt.savefig('rrmse_vs_alpha_gaussian.png', bbox_inches='tight', pad_inches=0)
# print(rrmse(img_noiseless, img_noisy))
# denoise_image(img_noisy, prior_type=MRFPriorType.HUBER)
# plt.imshow(final_image, cmap='gray')
# plt.title('Denoised Image with Quadratic Prior')
# plt.axis('off')
# print(rrmse(img_noiseless, img_noisy))
# plt.savefig('denoised_image_quadratic_prior.png', bbox_inches='tight', pad_inches=0)