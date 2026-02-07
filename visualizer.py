# import optuna
# import seaborn as sns
# import matplotlib.pyplot as plt
# import pandas as pd

# # Load study
# study = optuna.load_study(
#     study_name='denoising_hyperparameter_optimization',
#     storage='sqlite:///denoising_hyperparameter_optimization.db'
# )

# # Get DataFrame directly from study (fastest way)
# df = study.trials_dataframe()
# completed = df[df['state'] == 'COMPLETE'].copy()

# print(f"Total completed trials: {len(completed)}")

# # Downsample if needed
# max_trials = 500
# if len(completed) > max_trials:
#     # Method 1: Random sampling
#     # completed = completed.sample(n=max_trials, random_state=42)
    
#     # Method 2: Best trials + random rest
#     n_best = max_trials // 2
#     sorted_df = completed.sort_values('value')
#     best = sorted_df.iloc[:n_best]
#     rest = sorted_df.iloc[n_best:].sample(n=max_trials - n_best, random_state=42)
#     completed = pd.concat([best, rest])
    
#     print(f"Downsampled to {len(completed)} trials")

# # Extract parameter columns
# param_cols = [col for col in completed.columns if col.startswith('params_')]
# print(f"Parameters found: {[col.replace('params_', '') for col in param_cols]}")

# # Rename columns for cleaner display
# rename_dict = {col: col.replace('params_', '') for col in param_cols}
# plot_data = completed[param_cols + ['value']].rename(columns=rename_dict)

# print(f"\nPlot data shape: {plot_data.shape}")
# print(f"Columns: {plot_data.columns.tolist()}")d matplotlib. Here’s a step-by-step guide tailored to your MRI phantom example:


# # Create pairplot
# print("\nCreating pairplot...")
# g = sns.pairplot(
#     plot_data,
#     hue='value',
#     palette='viridis_r',
#     corner=True,  # Only lower triangle - 2x faster!
#     diag_kind='hist',
#     plot_kws={'alpha': 0.6, 's': 50},
#     diag_kws={'bins': 20, 'edgecolor': 'black'}
# )
# g.fig.suptitle('Parameter Pairplot (colored by RRMSE)', y=1.02)
# plt.savefig('parameter_pairplot.png', dpi=150, bbox_inches='tight')
# print("✓ Pairplot saved to 'parameter_pairplot.png'")
# plt.show()
# exit()
# print(f"Loaded study with {len(study.trials)} trials")
# print(f"Best value: {study.best_value:.6f}")
# print(f"Best params: {study.best_params}")

# # Set renderer for displaying plots (choose one)
# pio.renderers.default = 'browser'  # Opens in browser
# # pio.renderers.default = 'notebook'  # For Jupyter
# # pio.renderers.default = 'png'  # Static images

# # 1. Optimization History - shows how objective improves over trials
# fig = plot_optimization_history(study)
# fig.show()
# fig.write_html('optimization_history.html')

# # 2. Parameter Importances - shows which params matter most
# fig = plot_param_importances(study)
# fig.show()
# fig.write_html('param_importances.html')

# # 3. Parallel Coordinate Plot - visualize high-dimensional parameter space
# fig = plot_parallel_coordinate(study)
# fig.show()
# fig.write_html('parallel_coordinate.html')

# # 4. Contour Plot - 2D relationship between parameters and objective
# # For all parameter pairs
# fig = plot_contour(study)
# fig.show()
# fig.write_html('contour_all.html')

# # For specific parameters
# fig = plot_contour(study, params=['alpha', 'lr'])
# fig.show()
# fig.write_html('contour_alpha.html')

# # 5. Slice Plot - marginal effects of each parameter
# fig = plot_slice(study)
# fig.show()
# fig.write_html('slice_plot.html')

# # For specific parameters
# fig = plot_slice(study, params=['num_iterations', 'lr'])
# fig.show()

# # 6. EDF (Empirical Distribution Function) - compare trial distributions
# fig = plot_edf(study)
# fig.show()
# fig.write_html('edf_plot.html')

# # 7. Intermediate Values - for pruned trials (if you used pruning)
# fig = plot_intermediate_values(study)
# fig.show()
# fig.write_html('intermediate_values.html')

import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
import optuna

# Load and prepare data
study = optuna.load_study(
    study_name='denoising_hyperparameter_optimization_log',
    storage='sqlite:///denoising_hyperparameter_optimization_logarithmic.db'
)

df = study.trials_dataframe()
completed = df[df['state'] == 'COMPLETE'].copy()

print("Best trial:")
print(study.best_trial)
exit()
X = completed[['params_alpha', 'params_lr']].values
y = completed['value'].values

# Fit GP
kernel = ConstantKernel(1.0) * RBF([0.1, 0.01])
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, normalize_y=True)
gp.fit(X, y)

# Create prediction grid (log-scale)
alpha_range = np.logspace(np.log10(max(X[:, 0].min(), 1e-3)), 
                           np.log10(X[:, 0].max()), 100)
lr_range = np.logspace(np.log10(max(X[:, 1].min(), 1e-4)), 
                        np.log10(X[:, 1].max()), 100)
alpha_grid, lr_grid = np.meshgrid(alpha_range, lr_range)
X_pred = np.c_[alpha_grid.ravel(), lr_grid.ravel()]

y_pred, y_std = gp.predict(X_pred, return_std=True)
y_pred = y_pred.reshape(alpha_grid.shape)
y_std = y_std.reshape(alpha_grid.shape)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Mean prediction
ax = axes[0]
contour = ax.contourf(alpha_grid, lr_grid, y_pred, levels=30, cmap='viridis_r')
ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis_r', 
          edgecolors='white', s=100, alpha=0.8, linewidth=1.5)
best_idx = np.argmin(y)
ax.scatter(X[best_idx, 0], X[best_idx, 1], 
          c='red', marker='*', s=800, edgecolors='white', 
          linewidth=2, label=f'Best: {y[best_idx]:.4f}', zorder=10)
ax.set_xlabel('Alpha (Prior Strength)', fontsize=14)
ax.set_ylabel('Learning Rate', fontsize=14)
ax.set_title('GP Prediction: RRMSE Surface', fontsize=16, fontweight='bold')
ax.set_xscale('log')
ax.set_yscale('log')
plt.colorbar(contour, ax=ax, label='RRMSE')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, linewidth=0.5)

# Uncertainty
ax = axes[1]
contour2 = ax.contourf(alpha_grid, lr_grid, y_std, levels=30, cmap='YlOrRd')
ax.scatter(X[:, 0], X[:, 1], c='blue', s=80, alpha=0.6, 
          edgecolors='white', linewidth=1)
ax.set_xlabel('Alpha (Prior Strength)', fontsize=14)
ax.set_ylabel('Learning Rate', fontsize=14)
ax.set_title('GP Uncertainty', fontsize=16, fontweight='bold')
ax.set_xscale('log')
ax.set_yscale('log')
plt.colorbar(contour2, ax=ax, label='Std Dev')
ax.grid(True, alpha=0.3, linewidth=0.5)

plt.tight_layout()
plt.savefig('gp_simple.png', dpi=150, bbox_inches='tight')
plt.show()

# Find optimum
best_gp_idx = np.argmin(y_pred.ravel())
print(f"GP suggests trying:")
print(f"  Alpha: {X_pred[best_gp_idx, 0]:.6f}")
print(f"  Learning Rate: {X_pred[best_gp_idx, 1]:.6f}")
print(f"  Predicted RRMSE: {y_pred.ravel()[best_gp_idx]:.6f}")