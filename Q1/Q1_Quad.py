import scipy.io
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm, trange
from scipy.special import i0, i1
from enum import Enum
import optuna

data = scipy.io.loadmat('../data/assignmentImageDenoising_phantom.mat')
print(data.keys())

img_noisy = data['imageNoisy']
img_noiseless = data['imageNoiseless']

### NOTE Max of noisy is around 1.2 and min is around 0.01
### NOTE The std of img_noisy is around 0.039

class MRFPriorType(Enum):
    QUADRATIC = 1
    HUBER = 2
    LOGARITHMIC = 3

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

def compute_log_posterior(current_image, orig_image, prior_type, noise_prior_type, alpha):
    prior, _ = apply_prior(current_image, prior_type, alpha=1 - alpha)
    noise_prior, _ = apply_noise_prior(current_image, orig_image, noise_prior_type, alpha=alpha)
    log_posterior = np.sum(prior) + np.sum(noise_prior)
    return log_posterior

log_posteriors = []
def denoise_image(img_noisy, prior_type, noise_prior_type=NoisePriorType.GAUSSIAN, num_iterations=500, lr=0.02, alpha=0.5, gamma=0.1):
    global log_posteriors
    orig_image = img_noisy.copy()
    current_image = img_noisy.copy()
    prev_log_posterior = -np.inf
    prior, prior_derivative = apply_prior(current_image, prior_type, alpha=1-alpha)
    noise_prior, noise_derivative = apply_noise_prior(current_image, orig_image, noise_prior_type, alpha=alpha)
    prev_log_posterior = np.sum(prior) + np.sum(noise_prior)
    posterior_derivative = prior_derivative + noise_derivative
    log_posteriors.append(prev_log_posterior)
    grad_squared_sum = posterior_derivative**2
    monotonic_increase = True
    for i in range(num_iterations):
        adaptive_lr = lr / (1 + 0.01*i)
        # adaptive_lr = lr / (1e-6 + np.sqrt(grad_squared_sum))
        # if (compute_log_posterior(current_image + adaptive_lr * posterior_derivative, orig_image, prior_type, noise_prior_type, alpha) < prev_log_posterior):
        #     # print(prev_log_posterior, compute_log_posterior(current_image + adaptive_lr * posterior_derivative, orig_image, prior_type, noise_prior_type, alpha))
        #     print("Stopping early at iteration", i)
        #     break
        current_image += adaptive_lr * posterior_derivative
        if i > -1:
            rrmse_value = rrmse(img_noiseless, current_image)
            # print(f"Iteration {i+1}/{num_iterations}, RRMSE: {rrmse_value:.12f}")
        prior, prior_derivative = apply_prior(current_image, prior_type, alpha=1-alpha, gamma=gamma)
        noise_prior, noise_derivative = apply_noise_prior(current_image, orig_image, NoisePriorType.RICIAN, alpha=alpha)
        posterior_derivative = prior_derivative + noise_derivative
        grad_squared_sum += posterior_derivative**2
        log_posterior = np.sum(prior) + np.sum(noise_prior)
        log_posteriors.append(log_posterior)
        if (abs(log_posterior - prev_log_posterior) < 0.001):
            # print(i)
            # print("Stopping criterion met")
            break
        else:
            pass
            # print(abs(log_posterior - prev_log_posterior))
        prev_log_posterior = log_posterior
    return current_image, rrmse(img_noiseless, current_image)

def objective(trial):
    global sigma_for_rician
    prior_type = MRFPriorType.QUADRATIC
    num_iterations = 100
    lr = trial.suggest_float("lr", 0.005, 1)
    sigma = trial.suggest_float("sigma", 0.001, 0.3)
    sigma_for_rician = sigma
    alpha = trial.suggest_float("alpha", 0.0001, 1, log=True)
    # gamma = trial.suggest_float("gamma", 0.001, 0.5, log=True)
    _, rrmse_value = denoise_image(img_noisy, prior_type=prior_type, noise_prior_type=NoisePriorType.RICIAN, num_iterations=num_iterations, lr=lr, alpha=alpha)
    return rrmse_value

# study = optuna.create_study(direction="minimize", study_name="denoising_hyperparameter_optimization_quadratic", load_if_exists=True, storage="sqlite:///denoising_hyperparameter_optimization_quadratic.db")
# study.enqueue_trial({"lr": 0.34397347365037445,
# "sigma": 0.07773054652185554,
# "alpha": 0.004127518317504036,
# "gamma": 0.025821275967781856})
# study.optimize(objective, n_trials=5000)

loaded_study = optuna.load_study(study_name="denoising_hyperparameter_optimization_quadratic", storage="sqlite:///denoising_hyperparameter_optimization_quadratic.db")
best_trial = loaded_study.best_trial.params
dict_orig = {
    "lr": best_trial["lr"],
    "sigma": best_trial["sigma"],
    "alpha": best_trial["alpha"],
    # "gamma": best_trial["gamma"]
}
while True:
    study = optuna.create_study(direction="minimize", study_name="denoising_hyperparameter_optimization_quadratic", load_if_exists=True, storage="sqlite:///denoising_hyperparameter_optimization_quadratic.db")
    study.enqueue_trial(dict_orig)
    study.optimize(objective, n_trials=1)
    loaded_study = optuna.load_study(study_name="denoising_hyperparameter_optimization_quadratic", storage="sqlite:///denoising_hyperparameter_optimization_quadratic.db")
    best_trial = loaded_study.best_trial.params
    lr = best_trial["lr"]
    sigma_for_rician = best_trial["sigma"]
    alpha = best_trial["alpha"]
    # gamma = best_trial["gamma"]

    final_image, _ = denoise_image(img_noisy, prior_type=MRFPriorType.QUADRATIC, noise_prior_type=NoisePriorType.RICIAN, num_iterations=100, lr=lr, alpha=alpha)
    rrmse_orig = rrmse(img_noiseless, final_image)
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
            if key == "sigma":
                sigma_for_rician = new_value
            else:
                sigma_for_rician = best_trial["sigma"]
            if key == "alpha":
                temp_alpha = new_value
            else:
                temp_alpha = alpha
            temp_final_image, _ = denoise_image(img_noisy, prior_type=MRFPriorType.QUADRATIC, noise_prior_type=NoisePriorType.RICIAN, num_iterations=100, lr=temp_lr, alpha=temp_alpha)
            temp_rrmse = rrmse(img_noiseless, temp_final_image)
            if temp_rrmse < min_rrmse_new:
                min_rrmse_new = temp_rrmse
                argmin_rrmse_new = temp_params
    if min_rrmse_new < rrmse_orig:
        dict_orig = argmin_rrmse_new
        print(f"Found better hyperparameters: {argmin_rrmse_new} with RRMSE: {min_rrmse_new:.12f}")
    else:        
        print("No better hyperparameters found, stopping.")
        break    
        # print(f"RRMSE after denoising with {key} = {new_value}: {rrmse(img_noiseless, temp_final_image):.12f}")

log_posteriors = []

loaded_study = optuna.load_study(study_name="denoising_hyperparameter_optimization_quadratic", storage="sqlite:///denoising_hyperparameter_optimization_quadratic.db")
best_trial = loaded_study.best_trial.params
print("Best trial parameters:")
for key, value in best_trial.items():
    print(f"  {key}: {value}")
# best_trial["lr"] = 0.01
lr = best_trial["lr"]
sigma_for_rician = best_trial["sigma"]
alpha = best_trial["alpha"]

final_image, _ = denoise_image(img_noisy, prior_type=MRFPriorType.LOGARITHMIC, noise_prior_type=NoisePriorType.RICIAN, num_iterations=100, lr=lr, alpha=alpha)

plt.plot(log_posteriors)
plt.xlabel('Iteration')
plt.ylabel('Log Posterior')
# plt.title('Log Posterior vs Iteration for Logarithmic Prior')
plt.savefig('log_posterior_quadratic_prior.png')
plt.close()

plt.imshow(final_image, cmap='jet')
plt.axis('off')
plt.savefig('denoised_image_quadratic_prior.png', bbox_inches='tight', pad_inches=0)
plt.close()
print(f"RRMSE after denoising with best hyperparameters: {rrmse(img_noiseless, final_image):.12f}")
for key, value in best_trial.items():
    for new_value in [0.8*value, 1.2*value]:
        temp_params = best_trial.copy()
        temp_params[key] = new_value
        print(f"Testing {key}={new_value}")
        if key == "lr":
            temp_lr = new_value
        else:
            temp_lr = lr
        if key == "sigma":
            sigma_for_rician = new_value
        else:
            sigma_for_rician = best_trial["sigma"]
        if key == "alpha":
            temp_alpha = new_value
        else:
            temp_alpha = alpha
        temp_final_image, _ = denoise_image(img_noisy, prior_type=MRFPriorType.LOGARITHMIC, noise_prior_type=NoisePriorType.RICIAN, num_iterations=100, lr=temp_lr, alpha=temp_alpha)
        print(f"RRMSE after denoising with {key} = {new_value}: {rrmse(img_noiseless, temp_final_image):.12f}")
