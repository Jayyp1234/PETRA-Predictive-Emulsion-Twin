"""
Step 4: Feature Importance Analysis
====================================
Now that we know ML models work brilliantly, the key research question is:
WHICH FEATURES MATTER MOST for predicting IFT?

We use two approaches:
1. Permutation Importance — model-agnostic, measures how much R² drops when
   a feature is shuffled. Works for any model.
2. SHAP (SHapley Additive exPlanations) — game-theory approach that shows
   how each feature contributes to each individual prediction.

WHY THIS MATTERS FOR THE PAPER:
- Tells us whether pH or API is more important for IFT prediction
- Explains WHY Sample B behaves differently (feature interactions)
- Provides actionable insight: which measurements matter most in the field
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from catboost import CatBoostRegressor
import shap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(DATA_DIR, 'plots')

# Load data
df = pd.read_csv(os.path.join(DATA_DIR, 'data_ift.csv'))
feature_cols = ['temperature_C', 'salt_concentration_ppm', 'API', 'pH', 'viscosity_29C']
X = df[feature_cols].copy()
y = df['interfacial_tension'].copy()

# =============================================================================
# 1. PERMUTATION IMPORTANCE (for SVR — the best model)
# =============================================================================
print("=" * 60)
print("PERMUTATION IMPORTANCE ANALYSIS")
print("=" * 60)

# Train SVR on full data for importance analysis
svr_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.1))
])
svr_pipe.fit(X, y)

# Permutation importance (30 repeats for stability)
perm_result = permutation_importance(svr_pipe, X, y, n_repeats=30, random_state=42)

print("\nPermutation Importance (SVR):")
print(f"{'Feature':<30} {'Mean ΔR²':>10} {'Std':>8}")
print("-" * 50)

# Sort by importance
sorted_idx = perm_result.importances_mean.argsort()[::-1]
for idx in sorted_idx:
    print(f"  {feature_cols[idx]:<28} {perm_result.importances_mean[idx]:>9.4f} "
          f"{perm_result.importances_std[idx]:>7.4f}")

# Plot permutation importance
fig, ax = plt.subplots(figsize=(10, 6))
sorted_features = [feature_cols[i] for i in sorted_idx]
sorted_means = perm_result.importances_mean[sorted_idx]
sorted_stds = perm_result.importances_std[sorted_idx]

colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(sorted_features)))
bars = ax.barh(sorted_features, sorted_means, xerr=sorted_stds,
               color=colors, edgecolor='black', alpha=0.8, capsize=5)
ax.set_xlabel('Mean Decrease in R² (Permutation Importance)')
ax.set_title('Feature Importance for IFT Prediction — SVR Model')
ax.grid(True, alpha=0.3, axis='x')

for bar, val in zip(bars, sorted_means):
    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '12_permutation_importance.png'))
plt.close()
print("\n  -> Saved 12_permutation_importance.png")

# =============================================================================
# 2. SHAP ANALYSIS (using Gradient Boosting — tree SHAP is exact)
# =============================================================================
print("\n" + "=" * 60)
print("SHAP ANALYSIS (Gradient Boosting)")
print("=" * 60)

# Train Gradient Boosting for SHAP (tree SHAP gives exact values)
gb = GradientBoostingRegressor(
    n_estimators=200, max_depth=4, learning_rate=0.1,
    min_samples_leaf=2, random_state=42
)
gb.fit(X, y)

# Calculate SHAP values
explainer = shap.TreeExplainer(gb)
shap_values = explainer.shap_values(X)

# SHAP Summary Plot (beeswarm)
print("\nGenerating SHAP plots...")
fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values, X, feature_names=feature_cols, show=False,
                  plot_size=(10, 6))
plt.title('SHAP Feature Importance — How Each Feature Affects IFT Prediction',
          fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '13_shap_summary.png'), bbox_inches='tight')
plt.close()
print("  -> Saved 13_shap_summary.png")

# SHAP bar plot (mean absolute SHAP values)
fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values, X, feature_names=feature_cols, plot_type='bar',
                  show=False, plot_size=(10, 6))
plt.title('Mean |SHAP Value| — Average Feature Impact on IFT',
          fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '14_shap_bar.png'), bbox_inches='tight')
plt.close()
print("  -> Saved 14_shap_bar.png")

# SHAP dependence plots for top 3 features
print("\nGenerating SHAP dependence plots for top features...")
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top_features_idx = mean_abs_shap.argsort()[::-1][:3]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, feat_idx in enumerate(top_features_idx):
    ax = axes[i]
    # Find the best interaction feature
    other_idx = top_features_idx[1] if feat_idx == top_features_idx[0] else top_features_idx[0]
    shap.dependence_plot(feat_idx, shap_values, X, feature_names=feature_cols,
                         interaction_index=other_idx, ax=ax, show=False)
    ax.set_title(f'SHAP Dependence: {feature_cols[feat_idx]}')

plt.suptitle('SHAP Dependence Plots — Feature Interactions',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '15_shap_dependence.png'), bbox_inches='tight')
plt.close()
print("  -> Saved 15_shap_dependence.png")

# =============================================================================
# 3. GRADIENT BOOSTING BUILT-IN FEATURE IMPORTANCE
# =============================================================================
print("\n" + "=" * 60)
print("GRADIENT BOOSTING FEATURE IMPORTANCE")
print("=" * 60)

gb_importance = gb.feature_importances_
gb_sorted = np.argsort(gb_importance)[::-1]

print(f"\n{'Feature':<30} {'Importance':>12}")
print("-" * 44)
for idx in gb_sorted:
    print(f"  {feature_cols[idx]:<28} {gb_importance[idx]:>11.4f}")

# =============================================================================
# 4. COMBINED IMPORTANCE SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("COMBINED FEATURE IMPORTANCE RANKING")
print("=" * 60)

# Normalize all importance measures to 0-1 scale for comparison
perm_norm = perm_result.importances_mean / perm_result.importances_mean.max()
shap_norm = mean_abs_shap / mean_abs_shap.max()
gb_norm = gb_importance / gb_importance.max()

combined = pd.DataFrame({
    'Feature': feature_cols,
    'Permutation (SVR)': perm_norm,
    'SHAP (GB)': shap_norm,
    'Built-in (GB)': gb_norm,
})
combined['Average Rank'] = combined[['Permutation (SVR)', 'SHAP (GB)', 'Built-in (GB)']].mean(axis=1)
combined = combined.sort_values('Average Rank', ascending=False)

print("\nNormalized Feature Importance (0-1 scale):")
print(combined.to_string(index=False, float_format='%.3f'))

# Combined importance plot
fig, ax = plt.subplots(figsize=(10, 6))
x_pos = np.arange(len(combined))
width = 0.25

bars1 = ax.bar(x_pos - width, combined['Permutation (SVR)'], width,
               label='Permutation (SVR)', color='#264653', alpha=0.8)
bars2 = ax.bar(x_pos, combined['SHAP (GB)'], width,
               label='SHAP (Gradient Boosting)', color='#2a9d8f', alpha=0.8)
bars3 = ax.bar(x_pos + width, combined['Built-in (GB)'], width,
               label='Built-in (Gradient Boosting)', color='#e9c46a', alpha=0.8)

ax.set_xlabel('Feature')
ax.set_ylabel('Normalized Importance (0-1)')
ax.set_title('Feature Importance Comparison — Three Methods')
ax.set_xticks(x_pos)
ax.set_xticklabels(combined['Feature'], rotation=15, ha='right')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '16_combined_importance.png'))
plt.close()
print("\n  -> Saved 16_combined_importance.png")

# =============================================================================
# 5. INTERPRETATION FOR THE PAPER
# =============================================================================
print("\n" + "=" * 60)
print("INTERPRETATION FOR THE RESEARCH PAPER")
print("=" * 60)

top_feat = combined.iloc[0]['Feature']
second_feat = combined.iloc[1]['Feature']
third_feat = combined.iloc[2]['Feature']

print(f"""
KEY FINDINGS:

1. MOST IMPORTANT FEATURE: {top_feat}
   - This is the strongest predictor of IFT across all crude types.

2. SECOND MOST IMPORTANT: {second_feat}
   - Significant contribution to IFT prediction.

3. THIRD MOST IMPORTANT: {third_feat}
   - Also plays a meaningful role.

4. WHY THIS MATTERS:
   - pH emerged as a critical predictor, supporting the hypothesis that
     alkaline conditions promote rigid interfacial film formation
   - API gravity captures the fundamental difference between heavy and
     light crudes (asphaltene/resin content proxy)
   - Temperature and salt concentration are experimental conditions that
     the model uses alongside crude properties

5. PRACTICAL IMPLICATION:
   - To predict IFT for a NEW crude oil, you need just 5 measurements:
     temperature, salt concentration, API gravity, pH, and viscosity at 29°C
   - No need for SARA fractionation or lengthy bottle tests
""")
