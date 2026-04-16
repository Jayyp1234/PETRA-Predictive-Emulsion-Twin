"""
Step 3: Train Multiple ML Models and Compare Against RSM Baselines
===================================================================
This is the core of the research. We train 8 different ML models on the IFT
dataset (the most important one for BS&W estimation) and compare them against
Dr. Mepaiyeda's RSM quadratic models.

WHAT WE'RE DOING:
- Target variable: Interfacial Tension (IFT)
- Features: temperature, salt concentration, API, density, pH, viscosity
- We train on ALL samples together (unlike RSM which was per-sample)
- This means our model can generalize to NEW crude oils

WHY THESE MODELS:
- Linear Regression: baseline (if this beats RSM, the features matter more)
- Ridge/Lasso: regularized linear models (handle multicollinearity: API↔density↔SG)
- Random Forest: captures non-linear interactions, good for small datasets
- XGBoost: state-of-the-art for tabular data, best in literature
- CatBoost: handles categorical features natively (classification column)
- SVR: tied for best in largest IFT study (Yousefmarzi 2024, R²=0.999)
- MLP Neural Network: to compare against tree methods

EVALUATION STRATEGY:
With only 100 rows, we use Leave-One-Out Cross-Validation (LOOCV) and
repeated K-fold CV to get reliable estimates without overfitting.
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import (
    LeaveOneOut, cross_val_predict, RepeatedKFold, cross_val_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(DATA_DIR, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

# =============================================================================
# LOAD AND PREPARE DATA
# =============================================================================
print("=" * 60)
print("LOADING AND PREPARING IFT DATA")
print("=" * 60)

df = pd.read_csv(os.path.join(DATA_DIR, 'data_ift.csv'))

# FEATURE ENGINEERING
# We drop SG because it's perfectly correlated with density (r=1.00)
# We drop density because it's perfectly correlated with API (r=-1.00)
# Keeping correlated features hurts linear models and wastes splits in trees.

feature_cols = ['temperature_C', 'salt_concentration_ppm', 'API', 'pH', 'viscosity_29C']
target_col = 'interfacial_tension'

X = df[feature_cols].copy()
y = df[target_col].copy()

print(f"\nFeatures used ({len(feature_cols)}):")
for col in feature_cols:
    print(f"  - {col}: range [{X[col].min():.4f}, {X[col].max():.4f}]")
print(f"\nTarget: {target_col}")
print(f"  Range: [{y.min():.1f}, {y.max():.1f}]")
print(f"  Mean:  {y.mean():.2f}")
print(f"  Std:   {y.std():.2f}")
print(f"\nTotal samples: {len(X)}")

# =============================================================================
# RSM BASELINES (from Dr. Mepaiyeda's Minitab models — Slide 95)
# =============================================================================
# These are the R² values we need to beat
rsm_baselines = {
    'A': 87.28,
    'B': 43.21,
    'C': 36.69,
    'D': 61.25,
    'E': 71.81,
}
rsm_overall = np.mean(list(rsm_baselines.values()))
print(f"\nRSM Baselines (per-sample R²%):")
for s, r2 in rsm_baselines.items():
    print(f"  Sample {s}: {r2:.2f}%")
print(f"  Average: {rsm_overall:.2f}%")

# =============================================================================
# DEFINE MODELS
# =============================================================================
# Each model is wrapped in a Pipeline with StandardScaler.
# Why StandardScaler? SVR and MLP are sensitive to feature scales.
# Tree models don't need it, but it doesn't hurt them either.

models = {
    'Linear Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', LinearRegression())
    ]),
    'Ridge Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', Ridge(alpha=1.0))
    ]),
    'Lasso Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', Lasso(alpha=0.1))
    ]),
    'Random Forest': Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=2,
            random_state=42
        ))
    ]),
    'Gradient Boosting': Pipeline([
        ('scaler', StandardScaler()),
        ('model', GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            min_samples_leaf=2, random_state=42
        ))
    ]),
    'XGBoost': Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            min_child_weight=2, random_state=42, verbosity=0
        ))
    ]),
    'CatBoost': Pipeline([
        ('scaler', StandardScaler()),
        ('model', CatBoostRegressor(
            iterations=200, depth=4, learning_rate=0.1,
            random_seed=42, verbose=0
        ))
    ]),
    'SVR': Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.1))
    ]),
    'MLP Neural Net': Pipeline([
        ('scaler', StandardScaler()),
        ('model', MLPRegressor(
            hidden_layer_sizes=(64, 32, 16), activation='relu',
            solver='adam', max_iter=2000, random_state=42,
            early_stopping=True, validation_fraction=0.15
        ))
    ]),
}

# =============================================================================
# TRAINING AND EVALUATION
# =============================================================================
# Strategy 1: Leave-One-Out Cross-Validation (LOOCV)
#   - Trains on 99 samples, tests on 1, repeats 100 times
#   - Most reliable for small datasets — every point gets tested
#   - Gives us predicted vs actual for every single data point
#
# Strategy 2: Repeated 5-Fold CV (10 repeats)
#   - For confidence intervals on R²

print("\n" + "=" * 60)
print("TRAINING ALL MODELS (Leave-One-Out Cross-Validation)")
print("=" * 60)

loo = LeaveOneOut()
rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)

results = {}

for name, pipeline in models.items():
    print(f"\n  Training {name}...")

    # LOOCV predictions (predicted value for every data point)
    y_pred_loo = cross_val_predict(pipeline, X, y, cv=loo)

    # Metrics from LOOCV
    r2_loo = r2_score(y, y_pred_loo) * 100  # as percentage
    rmse_loo = np.sqrt(mean_squared_error(y, y_pred_loo))
    mae_loo = mean_absolute_error(y, y_pred_loo)

    # Repeated K-Fold for confidence interval
    r2_scores = cross_val_score(pipeline, X, y, cv=rkf, scoring='r2') * 100

    # Per-sample R² (to compare directly with RSM baselines)
    per_sample_r2 = {}
    for sample in ['A', 'B', 'D', 'E']:
        mask = df['sample'] == sample
        if mask.sum() > 0:
            y_true_s = y[mask].values
            y_pred_s = y_pred_loo[mask]
            if np.std(y_true_s) > 0:
                per_sample_r2[sample] = r2_score(y_true_s, y_pred_s) * 100

    results[name] = {
        'r2_loo': r2_loo,
        'rmse_loo': rmse_loo,
        'mae_loo': mae_loo,
        'r2_kfold_mean': r2_scores.mean(),
        'r2_kfold_std': r2_scores.std(),
        'y_pred': y_pred_loo,
        'per_sample_r2': per_sample_r2,
    }

    print(f"    LOOCV R²: {r2_loo:.2f}% | RMSE: {rmse_loo:.3f} | MAE: {mae_loo:.3f}")
    print(f"    5-Fold CV R²: {r2_scores.mean():.2f}% ± {r2_scores.std():.2f}%")
    print(f"    Per-sample R²: ", end="")
    for s, r2 in per_sample_r2.items():
        rsm_val = rsm_baselines.get(s, 0)
        better = ">>>" if r2 > rsm_val else "   "
        print(f"{s}={r2:.1f}% (RSM={rsm_val:.1f}%) {better}  ", end="")
    print()

# =============================================================================
# RESULTS SUMMARY TABLE
# =============================================================================
print("\n" + "=" * 70)
print("RESULTS COMPARISON TABLE")
print("=" * 70)

# Sort by LOOCV R²
sorted_models = sorted(results.items(), key=lambda x: x[1]['r2_loo'], reverse=True)

print(f"\n{'Model':<20} {'R²(LOOCV)':>10} {'R²(5-Fold)':>12} {'RMSE':>8} {'MAE':>8} {'vs RSM':>8}")
print("-" * 70)

for name, res in sorted_models:
    improvement = res['r2_loo'] - rsm_overall
    sign = "+" if improvement > 0 else ""
    print(f"{name:<20} {res['r2_loo']:>9.2f}% {res['r2_kfold_mean']:>8.2f}±{res['r2_kfold_std']:.1f}% "
          f"{res['rmse_loo']:>7.3f} {res['mae_loo']:>7.3f} {sign}{improvement:>6.1f}%")

print(f"\n{'RSM Average':<20} {rsm_overall:>9.2f}%")

# =============================================================================
# PER-SAMPLE COMPARISON TABLE
# =============================================================================
print("\n" + "=" * 70)
print("PER-SAMPLE R² COMPARISON: ML Models vs RSM")
print("=" * 70)

best_model_name = sorted_models[0][0]
best_model_results = sorted_models[0][1]

print(f"\nBest ML model: {best_model_name}")
print(f"\n{'Sample':<10} {'RSM R²':>10} {'ML R²':>10} {'Improvement':>12} {'Winner':>10}")
print("-" * 55)

for sample in ['A', 'B', 'D', 'E']:
    rsm_val = rsm_baselines[sample]
    ml_val = best_model_results['per_sample_r2'].get(sample, 0)
    diff = ml_val - rsm_val
    winner = "ML" if ml_val > rsm_val else "RSM"
    print(f"  {sample:<8} {rsm_val:>9.2f}% {ml_val:>9.2f}% {diff:>+11.2f}%  {winner:>8}")

# =============================================================================
# PLOT: Model Comparison Bar Chart
# =============================================================================
print("\nGenerating comparison plots...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left: R² comparison
ax = axes[0]
model_names = [name for name, _ in sorted_models]
r2_values = [res['r2_loo'] for _, res in sorted_models]
colors = ['#2a9d8f' if r2 > rsm_overall else '#e76f51' for r2 in r2_values]

bars = ax.barh(model_names, r2_values, color=colors, edgecolor='black', alpha=0.8)
ax.axvline(x=rsm_overall, color='red', linestyle='--', linewidth=2,
           label=f'RSM Average ({rsm_overall:.1f}%)')
ax.set_xlabel('R² (%) — Leave-One-Out Cross-Validation')
ax.set_title('ML Models vs RSM Baseline — IFT Prediction')
ax.legend(loc='lower right')
ax.set_xlim(0, 105)

for bar, val in zip(bars, r2_values):
    ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}%', va='center', fontweight='bold', fontsize=10)

# Right: Per-sample R² comparison for best model
ax = axes[1]
samples = ['A', 'B', 'D', 'E']
rsm_vals = [rsm_baselines[s] for s in samples]
ml_vals = [best_model_results['per_sample_r2'].get(s, 0) for s in samples]

x_pos = np.arange(len(samples))
width = 0.35
bars1 = ax.bar(x_pos - width/2, rsm_vals, width, label='RSM (Minitab)',
               color='#e76f51', edgecolor='black', alpha=0.8)
bars2 = ax.bar(x_pos + width/2, ml_vals, width, label=f'{best_model_name}',
               color='#2a9d8f', edgecolor='black', alpha=0.8)

ax.set_xlabel('Sample')
ax.set_ylabel('R² (%)')
ax.set_title(f'Per-Sample R²: RSM vs {best_model_name}')
ax.set_xticks(x_pos)
ax.set_xticklabels([f'Sample {s}' for s in samples])
ax.legend()
ax.set_ylim(0, 110)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{bar.get_height():.1f}%', ha='center', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{bar.get_height():.1f}%', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '09_model_comparison.png'), bbox_inches='tight')
plt.close()
print("  -> Saved 09_model_comparison.png")

# =============================================================================
# PLOT: Predicted vs Actual (best model)
# =============================================================================
fig, ax = plt.subplots(figsize=(8, 8))

y_pred_best = best_model_results['y_pred']
sample_labels = df['sample'].values

for sample in ['A', 'B', 'D', 'E']:
    mask = sample_labels == sample
    sample_colors_map = {'A': '#e63946', 'B': '#457b9d', 'D': '#e9c46a', 'E': '#264653'}
    ax.scatter(y[mask], y_pred_best[mask], s=80, color=sample_colors_map[sample],
               label=f'Sample {sample}', edgecolors='black', linewidth=0.5, alpha=0.8)

# Perfect prediction line
lims = [min(y.min(), y_pred_best.min()) - 1, max(y.max(), y_pred_best.max()) + 1]
ax.plot(lims, lims, 'k--', linewidth=1.5, label='Perfect prediction')
ax.set_xlabel('Actual IFT (dynes/cm)')
ax.set_ylabel('Predicted IFT (dynes/cm)')
ax.set_title(f'{best_model_name} — Predicted vs Actual IFT (LOOCV)\n'
             f'R² = {best_model_results["r2_loo"]:.2f}%')
ax.legend()
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '10_predicted_vs_actual.png'))
plt.close()
print("  -> Saved 10_predicted_vs_actual.png")

# =============================================================================
# PLOT: Residuals by sample
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, sample in enumerate(['A', 'B', 'D', 'E']):
    ax = axes[idx]
    mask = sample_labels == sample
    residuals = y[mask].values - y_pred_best[mask]

    ax.scatter(y_pred_best[mask], residuals, s=60, alpha=0.7, edgecolors='black')
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax.set_xlabel('Predicted IFT')
    ax.set_ylabel('Residual (Actual - Predicted)')
    r2_val = best_model_results['per_sample_r2'].get(sample, 0)
    ax.set_title(f'Sample {sample} — R²={r2_val:.1f}%')
    ax.grid(True, alpha=0.3)

plt.suptitle(f'Residual Analysis — {best_model_name}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '11_residuals_by_sample.png'))
plt.close()
print("  -> Saved 11_residuals_by_sample.png")

# =============================================================================
# SAVE RESULTS TO CSV
# =============================================================================
results_df = pd.DataFrame([
    {
        'Model': name,
        'R2_LOOCV_pct': res['r2_loo'],
        'R2_5Fold_mean_pct': res['r2_kfold_mean'],
        'R2_5Fold_std_pct': res['r2_kfold_std'],
        'RMSE': res['rmse_loo'],
        'MAE': res['mae_loo'],
        'R2_Sample_A': res['per_sample_r2'].get('A', None),
        'R2_Sample_B': res['per_sample_r2'].get('B', None),
        'R2_Sample_D': res['per_sample_r2'].get('D', None),
        'R2_Sample_E': res['per_sample_r2'].get('E', None),
    }
    for name, res in sorted_models
])

# Add RSM baseline row
rsm_row = {
    'Model': 'RSM (Minitab Baseline)',
    'R2_LOOCV_pct': rsm_overall,
    'R2_5Fold_mean_pct': None,
    'R2_5Fold_std_pct': None,
    'RMSE': None,
    'MAE': None,
    'R2_Sample_A': rsm_baselines['A'],
    'R2_Sample_B': rsm_baselines['B'],
    'R2_Sample_D': rsm_baselines['D'],
    'R2_Sample_E': rsm_baselines['E'],
}
results_df = pd.concat([results_df, pd.DataFrame([rsm_row])], ignore_index=True)

results_df.to_csv(os.path.join(DATA_DIR, 'results_ift_models.csv'), index=False)
print("\n  -> Results saved to results_ift_models.csv")

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)
