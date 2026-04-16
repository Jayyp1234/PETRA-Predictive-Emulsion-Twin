"""
Step 7: Rigorous Validation — Leave-One-Sample-Out (LOSO)
==========================================================
This is the MOST HONEST test we can run:
  Train on 3 crude oils → Predict the 4th entirely.

If this works, the model truly generalizes to unseen crudes.
If it fails, the model is just memorizing sample-specific patterns.

This is the test that separates a real contribution from hype.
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
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(DATA_DIR, 'plots')

# Load IFT data (core dataset)
df = pd.read_csv(os.path.join(DATA_DIR, 'data_ift.csv'))
feature_cols = ['temperature_C', 'salt_concentration_ppm', 'API', 'pH', 'viscosity_29C']
target_col = 'interfacial_tension'

samples = df['sample'].unique()

# =============================================================================
# TEST 1: Leave-One-Sample-Out (LOSO) Cross-Validation
# =============================================================================
# Train on 3 samples, predict the 4th. Repeat for each sample.
# This answers: "Can the model predict IFT for a COMPLETELY NEW crude oil?"

print("=" * 70)
print("LEAVE-ONE-SAMPLE-OUT (LOSO) VALIDATION")
print("=" * 70)
print("\nThis trains on 3 crude oils and predicts the 4th entirely.")
print("It's the hardest possible test — the model has NEVER seen this crude.\n")

models = {
    'SVR': lambda: Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.1))
    ]),
    'Gradient Boosting': lambda: Pipeline([
        ('scaler', StandardScaler()),
        ('model', GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                            learning_rate=0.1, min_samples_leaf=2,
                                            random_state=42))
    ]),
    'XGBoost': lambda: Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1,
                               min_child_weight=2, random_state=42, verbosity=0))
    ]),
    'CatBoost': lambda: Pipeline([
        ('scaler', StandardScaler()),
        ('model', CatBoostRegressor(iterations=200, depth=4, learning_rate=0.1,
                                     random_seed=42, verbose=0))
    ]),
}

# Store results
loso_results = {}

for model_name, model_fn in models.items():
    print(f"\n  Model: {model_name}")
    print(f"  {'Left-out':<12} {'Train on':<20} {'R²':>8} {'RMSE':>8} {'MAE':>8} {'Verdict':>10}")
    print(f"  {'-'*68}")

    all_y_true = []
    all_y_pred = []
    per_sample = {}

    for test_sample in samples:
        # Train on everything EXCEPT the test sample
        train_mask = df['sample'] != test_sample
        test_mask = df['sample'] == test_sample

        X_train = df.loc[train_mask, feature_cols]
        y_train = df.loc[train_mask, target_col]
        X_test = df.loc[test_mask, feature_cols]
        y_test = df.loc[test_mask, target_col]

        train_samples = df.loc[train_mask, 'sample'].unique()

        # Train and predict
        pipe = model_fn()
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        r2 = r2_score(y_test, y_pred) * 100
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        verdict = "GOOD" if r2 > 70 else ("OK" if r2 > 50 else "WEAK")
        print(f"  {test_sample:<12} {','.join(train_samples):<20} {r2:>7.1f}% {rmse:>7.3f} {mae:>7.3f} {verdict:>10}")

        per_sample[test_sample] = {'r2': r2, 'rmse': rmse, 'mae': mae, 'y_pred': y_pred}
        all_y_true.extend(y_test.values)
        all_y_pred.extend(y_pred)

    # Overall LOSO R²
    overall_r2 = r2_score(all_y_true, all_y_pred) * 100
    overall_rmse = np.sqrt(mean_squared_error(all_y_true, all_y_pred))
    print(f"\n  OVERALL LOSO R²: {overall_r2:.2f}%  (RMSE: {overall_rmse:.3f})")

    loso_results[model_name] = {
        'overall_r2': overall_r2,
        'overall_rmse': overall_rmse,
        'per_sample': per_sample,
        'all_y_true': np.array(all_y_true),
        'all_y_pred': np.array(all_y_pred),
    }

# =============================================================================
# TEST 2: Comparison — LOOCV vs LOSO
# =============================================================================
print("\n" + "=" * 70)
print("COMPARISON: LOOCV vs LOSO (Leave-One-Sample-Out)")
print("=" * 70)
print(f"\n{'Model':<22} {'LOOCV R²':>10} {'LOSO R²':>10} {'Drop':>10} {'Interpretation':>20}")
print("-" * 74)

loocv_r2 = {'SVR': 99.60, 'Gradient Boosting': 99.21, 'XGBoost': 99.14, 'CatBoost': 99.33}

for name in loso_results:
    loocv = loocv_r2.get(name, 0)
    loso = loso_results[name]['overall_r2']
    drop = loocv - loso
    if loso > 90:
        interp = "Excellent"
    elif loso > 70:
        interp = "Good"
    elif loso > 50:
        interp = "Moderate"
    else:
        interp = "Needs more data"
    print(f"  {name:<20} {loocv:>9.2f}% {loso:>9.2f}% {drop:>+9.2f}% {interp:>18}")

# =============================================================================
# PLOT: LOSO results
# =============================================================================
print("\nGenerating LOSO validation plots...")

best_model = max(loso_results, key=lambda k: loso_results[k]['overall_r2'])
best = loso_results[best_model]

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

sample_colors = {'A': '#e63946', 'B': '#457b9d', 'D': '#e9c46a', 'E': '#264653'}

for idx, sample in enumerate(['A', 'B', 'D', 'E']):
    ax = axes[idx // 2][idx % 2]

    ps = best['per_sample'][sample]
    y_test = df.loc[df['sample'] == sample, target_col].values
    y_pred = ps['y_pred']

    # Plot actual vs predicted across conditions
    ax.plot(range(len(y_test)), y_test, 'o-', color=sample_colors[sample],
            label=f'Actual (Sample {sample})', linewidth=2, markersize=8)
    ax.plot(range(len(y_pred)), y_pred, 's--', color='gray',
            label=f'Predicted ({best_model})', linewidth=2, markersize=8)

    # Fill between for error visualization
    ax.fill_between(range(len(y_test)), y_test, y_pred,
                     alpha=0.2, color=sample_colors[sample])

    props = df[df['sample'] == sample].iloc[0]
    ax.set_xlabel('Data Point Index')
    ax.set_ylabel('IFT (dynes/cm)')
    ax.set_title(f'Sample {sample} (API={props["API"]}, pH={props["pH"]})\n'
                 f'Trained on {", ".join([s for s in samples if s != sample])} — '
                 f'R² = {ps["r2"]:.1f}%', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle(f'Leave-One-Sample-Out Validation — {best_model}\n'
             f'Each panel shows predictions for a crude oil the model has NEVER seen',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '19_loso_validation.png'), bbox_inches='tight', dpi=150)
plt.close()
print("  -> Saved 19_loso_validation.png")

# Overall predicted vs actual
fig, ax = plt.subplots(figsize=(8, 8))
for sample in ['A', 'B', 'D', 'E']:
    mask = df['sample'] == sample
    y_true_s = df.loc[mask, target_col].values
    y_pred_s = best['per_sample'][sample]['y_pred']
    ax.scatter(y_true_s, y_pred_s, s=80, color=sample_colors[sample],
               label=f'{sample} (R²={best["per_sample"][sample]["r2"]:.1f}%)',
               edgecolors='black', linewidth=0.5, alpha=0.8)

lims = [0, 26]
ax.plot(lims, lims, 'k--', linewidth=1.5, label='Perfect prediction')
ax.set_xlabel('Actual IFT (dynes/cm)', fontsize=12)
ax.set_ylabel('Predicted IFT (dynes/cm)', fontsize=12)
ax.set_title(f'Leave-One-Sample-Out: {best_model}\n'
             f'Overall R² = {best["overall_r2"]:.2f}% '
             f'(each point predicted from model trained WITHOUT that crude)',
             fontweight='bold')
ax.legend(loc='upper left')
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '20_loso_pred_vs_actual.png'), dpi=150)
plt.close()
print("  -> Saved 20_loso_pred_vs_actual.png")

# =============================================================================
# TEST 3: Residual analysis — are errors random or systematic?
# =============================================================================
print("\n" + "=" * 70)
print("RESIDUAL ANALYSIS — Are errors random or systematic?")
print("=" * 70)

for sample in ['A', 'B', 'D', 'E']:
    ps = best['per_sample'][sample]
    y_test = df.loc[df['sample'] == sample, target_col].values
    residuals = y_test - ps['y_pred']
    print(f"\n  Sample {sample}:")
    print(f"    Mean residual: {residuals.mean():+.3f} (should be ~0 if unbiased)")
    print(f"    Std residual:  {residuals.std():.3f}")
    print(f"    Max error:     {np.max(np.abs(residuals)):.3f} dynes/cm")
    if abs(residuals.mean()) > 1.0:
        print(f"    ⚠ SYSTEMATIC BIAS detected — model consistently over/under-predicts")
    else:
        print(f"    ✓ No significant systematic bias")

# =============================================================================
# FINAL HONEST ASSESSMENT
# =============================================================================
print("\n" + "=" * 70)
print("FINAL HONEST ASSESSMENT")
print("=" * 70)

overall_loso = best['overall_r2']

print(f"""
VALIDATION SUMMARY ({best_model}):

  LOOCV R²:                    99.60%  (within-distribution test)
  Leave-One-Sample-Out R²:     {overall_loso:.2f}%  (out-of-distribution test)
  Gap:                         {99.60 - overall_loso:.2f} percentage points

INTERPRETATION:
""")

if overall_loso > 90:
    print("""  STRONG GENERALIZATION. The model can predict IFT for crude oils
  it has never seen, using only their basic properties.
  This supports the claim that the model has learned genuine physical
  relationships, not just memorized sample-specific patterns.""")
elif overall_loso > 70:
    print("""  GOOD GENERALIZATION with caveats. The model captures broad trends
  across crude types but loses accuracy on some specific crudes.
  The drop from LOOCV suggests some sample-specific patterns were
  being exploited. More crude oil samples would strengthen the model.""")
elif overall_loso > 50:
    print("""  MODERATE GENERALIZATION. The model captures some cross-sample
  patterns but struggles with certain crude types. The LOOCV R² is
  optimistic. More diverse training data is needed.""")
else:
    print("""  WEAK GENERALIZATION. The high LOOCV R² was largely driven by
  the model learning sample-specific patterns rather than general
  physics. The model needs significantly more diverse training data
  to be reliable for new crude oils.""")

print(f"""
WHAT THIS MEANS FOR THE PAPER:
  - Report BOTH LOOCV R² (99.6%) AND LOSO R² ({overall_loso:.1f}%)
  - The LOSO R² is the more honest number
  - State clearly that the model was validated on 4 crude oil types
  - Recommend expanding to 10+ samples for robust generalization
  - The proof-of-concept is valid: ML >> RSM for this application
""")
