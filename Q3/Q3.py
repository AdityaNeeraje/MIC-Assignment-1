import scipy.io
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm, trange
from scipy.special import i0, i1
from enum import Enum
import h5py
from numpy.lib.stride_tricks import sliding_window_view


file = h5py.File('../data/assignmentImageDenoising_microscopy.mat', 'r')
noiseless_image = np.array(file['microscopyImageOrig']).transpose(1,2,0)
noisy_image = np.array(file['microscopyImageNoisyScale350sigma0point06']).transpose(1,2,0)
noisy_image = noisy_image[:, :, [2, 1, 0]]

noisy_image = noisy_image/255
noiseless_image = noiseless_image/255

class MRFPriorType(Enum):
    SQUARE_QUADRATIC = 2
    QUADRATIC = 1
    L1 = 3

class NoisePriorType(Enum):
    GAUSSIAN = 1
    RICIAN = 2

def rrmse(true_image, predicted_image):
    return np.sqrt((np.sum((np.abs(true_image) - np.abs(predicted_image))**2))/(np.sum(np.abs(true_image)**2)))

def prior_1(current_image):
    return np.sum(current_image**2, axis=-1), 2*current_image

def prior_2(current_image):
    sqrt_term = np.sqrt(np.sum(current_image**2, axis=-1, keepdims=True) + 1e-10)
    return sqrt_term.squeeze(axis=-1), current_image/sqrt_term
    # abs_current_image = np.abs(current_image)
    # return np.where(abs_current_image < gamma, 0.5 * (abs_current_image**2), gamma*(abs_current_image - 0.5 * gamma)), np.where(abs_current_image < gamma, abs_current_image, gamma)*np.sign(current_image)

def prior_3(current_image):
    return np.sum(np.abs(current_image), axis=-1), np.sign(current_image)
    # abs_current_image = np.abs(current_image)
    # return abs_current_image*gamma-gamma**2*np.log(1 + abs_current_image/gamma), (gamma-gamma**2/(gamma + abs_current_image))*np.sign(current_image)

def apply_prior(orig_image, prior_type, alpha=1):
    shifteds = np.stack([np.roll(orig_image, 1, axis=0), np.roll(orig_image, -1, axis=0),
                np.roll(orig_image, 1, axis=1), np.roll(orig_image, -1, axis=1)], axis=0)
    ### NOTE to myself: keep track of which direction corresponds to gradient ascent
    shifteds = orig_image[np.newaxis, :, :, :] - shifteds
    ### NOTE that all prior functions assume abs has not been called
    if prior_type == MRFPriorType.SQUARE_QUADRATIC:
        # Quadratic Prior
        shifteds, derivative = prior_1(shifteds)
    elif prior_type == MRFPriorType.QUADRATIC:
        # Discontinuity-adaptive Huber Prior
        shifteds, derivative = prior_2(shifteds)
    else:
        # Discontinuity-adaptive function
        shifteds, derivative = prior_3(shifteds)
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
        # Since we are having 3 dimensions, I think we need to sum over the last axis
        noise_prior = noise_prior.sum(axis=-1)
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

# def denoise_image(
#     img_noisy,
#     prior_type,
#     noise_prior_type=NoisePriorType.GAUSSIAN,
#     num_iterations=500,
#     lr=0.02,
#     alpha=0.5,
#     beta1=0.9,
#     beta2=0.999,
#     eps=1e-8,
# ):
#     orig_image = img_noisy.copy()
#     current_image = img_noisy.copy()

#     # Adam state
#     m = np.zeros_like(current_image)
#     v = np.zeros_like(current_image)

#     # Initial posterior
#     prior, prior_derivative = apply_prior(current_image, prior_type, alpha=1 - alpha)
#     noise_prior, noise_derivative = apply_noise_prior(
#         current_image, orig_image, noise_prior_type, alpha=alpha
#     )

#     prev_log_posterior = np.sum(prior) + np.sum(noise_prior)

#     for t in range(1, num_iterations + 1):
#         grad = prior_derivative + noise_derivative

#         # Adam updates
#         m = beta1 * m + (1 - beta1) * grad
#         v = beta2 * v + (1 - beta2) * (grad ** 2)

#         m_hat = m / (1 - beta1 ** t)
#         v_hat = v / (1 - beta2 ** t)

#         current_image += lr * m_hat / (np.sqrt(v_hat) + eps)

#         # Projection to valid intensity range
#         current_image = np.clip(current_image, 0.0, 1.0)

#         # Recompute posterior
#         prior, prior_derivative = apply_prior(current_image, prior_type, alpha=1 - alpha)
#         noise_prior, noise_derivative = apply_noise_prior(
#             current_image, orig_image, noise_prior_type, alpha=alpha
#         )

#         log_posterior = np.sum(prior) + np.sum(noise_prior)

#         # Optional monotonicity check (Adam may violate slightly early)
#         if log_posterior < prev_log_posterior - 1e-6:
#             pass  # expected occasionally with Adam

#         prev_log_posterior = log_posterior

#     return current_image, rrmse(noiseless_image, current_image)

def compute_log_posterior(current_image, orig_image, prior_type, noise_prior_type, alpha):
    prior, _ = apply_prior(current_image, prior_type, alpha=1 - alpha)
    noise_prior, _ = apply_noise_prior(current_image, orig_image, noise_prior_type, alpha=alpha)
    log_posterior = np.sum(prior) + np.sum(noise_prior)
    return log_posterior

log_posteriors = []
def denoise_image(img_noisy, prior_type, noise_prior_type=NoisePriorType.GAUSSIAN, num_iterations=500, lr=0.02, alpha=0.5):
    global log_posteriors
    orig_image = img_noisy.copy()
    current_image = img_noisy.copy()
    prev_log_posterior = -np.inf
    prior, prior_derivative = apply_prior(current_image, prior_type, alpha=1-alpha)
    noise_prior, noise_derivative = apply_noise_prior(current_image, orig_image, noise_prior_type, alpha=alpha)
    prev_log_posterior = np.sum(prior) + np.sum(noise_prior)
    log_posteriors.append(prev_log_posterior)
    posterior_derivative = prior_derivative + noise_derivative
    grad_squared_sum = posterior_derivative**2
    monotonic_increase = True
    for i in range(num_iterations):
        # adaptive_lr = 0.01
        # while compute_log_posterior(current_image + adaptive_lr * posterior_derivative, orig_image, prior_type, noise_prior_type, alpha) < prev_log_posterior:
        #     print("decreasing lr from ", adaptive_lr, end="")
        #     adaptive_lr *= 0.5
        adaptive_lr = lr / (1 + 0.02*i) 
        if (compute_log_posterior(current_image + adaptive_lr * posterior_derivative, orig_image, prior_type, noise_prior_type, alpha) < prev_log_posterior):
            break
        # adaptive_lr = lr / (1e-6 + np.sqrt(grad_squared_sum))
        current_image += adaptive_lr * posterior_derivative
        if i > -1:
            rrmse_value = rrmse(noiseless_image, current_image)
            # print(f"Iteration {i+1}/{num_iterations}, RRMSE: {rrmse_value:.12f}")
        prior, prior_derivative = apply_prior(current_image, prior_type, alpha=1-alpha)
        noise_prior, noise_derivative = apply_noise_prior(current_image, orig_image, NoisePriorType.GAUSSIAN, alpha=alpha)
        posterior_derivative = prior_derivative + noise_derivative
        grad_squared_sum += posterior_derivative**2
        log_posterior = np.sum(prior) + np.sum(noise_prior)
        log_posteriors.append(log_posterior)
        if (abs(log_posterior - prev_log_posterior) < 0.01):
            print("Stopping criterion met")
            break
        else:
            pass
            # print(abs(log_posterior - prev_log_posterior))
        if log_posterior - prev_log_posterior < -1e-5:
            print(i, log_posterior, prev_log_posterior)
            monotonic_increase = False
        prev_log_posterior = log_posterior
    return current_image, rrmse(noiseless_image, current_image)

def objective(trial):
    prior_type = MRFPriorType.SQUARE_QUADRATIC
    num_iterations = trial.suggest_int("num_iterations", 5, 200)
    lr = trial.suggest_float("lr", 0.005, 0.05, log=True)
    # sigma = trial.suggest_float("sigma", 0.01, 0.011)
    # sigma_for_rician = sigma
    alpha = trial.suggest_float("alpha", 0.0001, 0.9, log=True)
    _, rrmse_value = denoise_image(noisy_image, prior_type=prior_type, noise_prior_type=NoisePriorType.GAUSSIAN, num_iterations=num_iterations, lr=lr, alpha=alpha)
    return rrmse_value

import optuna
# study = optuna.create_study(direction="minimize", study_name="MRF_Denoising_Optuna_Study_square_quadratic_with_diff_stopping_armijo", load_if_exists=True, storage="sqlite:///mrf_denoising_optuna_study_square_quadratic_with_diff_stopping_armijo.db")
# if len(study.trials) == 0:
#     study.enqueue_trial({"lr": 0.02, "alpha": 0.5})
# study.optimize(objective, n_trials=10)

loaded_study = optuna.load_study(study_name="MRF_Denoising_Optuna_Study_square_quadratic_with_diff_stopping_armijo", storage="sqlite:///mrf_denoising_optuna_study_square_quadratic_with_diff_stopping_armijo.db")
print("Best trial:")
trial = loaded_study.best_trial
print(f"  Value: {trial.value}")
print("  Params: ")
for key, value in trial.params.items():
    print(f"    {key}: {value}")    
dict_orig = trial.params
while True:
    study = optuna.create_study(direction="minimize", study_name="MRF_Denoising_Optuna_Study_square_quadratic_with_diff_stopping_armijo", load_if_exists=True, storage="sqlite:///mrf_denoising_optuna_study_square_quadratic_with_diff_stopping_armijo.db")
    study.enqueue_trial(dict_orig)
    study.optimize(objective, n_trials=1)
    loaded_study = optuna.load_study(study_name="MRF_Denoising_Optuna_Study_square_quadratic_with_diff_stopping_armijo", storage="sqlite:///mrf_denoising_optuna_study_square_quadratic_with_diff_stopping_armijo.db")
    best_trial = loaded_study.best_trial.params
    lr = best_trial["lr"]
    alpha = best_trial["alpha"]
    try:
        test_num_iterations = best_trial["num_iterations"]  
    except:
        test_num_iterations = 100
    # gamma = best_trial["gamma"]

    final_image, _ = denoise_image(noisy_image, prior_type=MRFPriorType.SQUARE_QUADRATIC, noise_prior_type=NoisePriorType.GAUSSIAN, num_iterations=test_num_iterations, lr=lr, alpha=alpha)
    rrmse_orig = rrmse(noiseless_image, final_image)
    min_rrmse_new, argmin_rrmse_new = float('inf'), None
    for key, value in best_trial.items():
        for new_value in [0.8*value, 1.2*value]:
            temp_params = best_trial.copy()
            temp_params[key] = new_value
            print(f"Testing {key}={new_value}")
            if key == "lr":
                temp_lr = new_value
            else:
                temp_lr = lr
            if key == "alpha":
                temp_alpha = new_value
            else:
                temp_alpha = alpha
            if key == "num_iterations":
                temp_num_iterations = int(new_value)
            else:              
                temp_num_iterations = test_num_iterations
            temp_final_image, _ = denoise_image(noisy_image, prior_type=MRFPriorType.SQUARE_QUADRATIC, noise_prior_type=NoisePriorType.GAUSSIAN, num_iterations=temp_num_iterations, lr=temp_lr, alpha=temp_alpha)
            temp_rrmse = rrmse(noiseless_image, temp_final_image)
            if temp_rrmse < min_rrmse_new:
                min_rrmse_new = temp_rrmse
                argmin_rrmse_new = temp_params
    if min_rrmse_new + 1e-4 < rrmse_orig:
        dict_orig = argmin_rrmse_new
        print(f"Found better hyperparameters: {argmin_rrmse_new} with RRMSE: {min_rrmse_new:.12f}")
    else:        
        print("No better hyperparameters found, stopping.")
        break    

loaded_study = optuna.load_study(study_name="MRF_Denoising_Optuna_Study_square_quadratic_with_diff_stopping_armijo", storage="sqlite:///mrf_denoising_optuna_study_square_quadratic_with_diff_stopping_armijo.db")
best_trial = loaded_study.best_trial.params
lr = best_trial["lr"]
alpha = best_trial["alpha"]
try:    test_num_iterations = best_trial["num_iterations"]
except: test_num_iterations = 100
log_posteriors = []
final_image, cost = denoise_image(noisy_image, prior_type=MRFPriorType.SQUARE_QUADRATIC, noise_prior_type=NoisePriorType.GAUSSIAN, num_iterations=test_num_iterations, lr=lr, alpha=alpha)

plt.plot(log_posteriors)
plt.title('Log Posterior over Iterations (Square Quadratic Prior)')
plt.xlabel('Iteration')
plt.ylabel('Log Posterior')
plt.savefig('log_posterior_square_quadratic_prior_left_for_more_iters', bbox_inches='tight', pad_inches=0)
plt.imshow(final_image, cmap='jet')
# plt.title('Denoised Image with Quadratic Prior (alpha=0.33)')
plt.axis('off')
plt.savefig('denoised_image_square_quadratic_prior_alpha_0.33.png', bbox_inches='tight', pad_inches=0)
for key, value in best_trial.items():
    for new_value in [0.8*value, 1.2*value]:
        temp_params = best_trial.copy()
        temp_params[key] = new_value
        print(f"Testing {key}={new_value}")
        if key == "lr":
            temp_lr = new_value
        else:
            temp_lr = lr
        if key == "alpha":
            temp_alpha = new_value
        else:
            temp_alpha = alpha
        if key == "num_iterations":
            temp_num_iterations = int(new_value)
        else:              
            temp_num_iterations = test_num_iterations
        temp_final_image, _ = denoise_image(noisy_image, prior_type=MRFPriorType.SQUARE_QUADRATIC, noise_prior_type=NoisePriorType.GAUSSIAN, num_iterations=temp_num_iterations, lr=temp_lr, alpha=temp_alpha)
        print(f"RRMSE after denoising with {key} = {new_value}: {rrmse(noiseless_image, temp_final_image):.12f}")
