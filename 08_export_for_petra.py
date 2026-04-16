"""
Step 8: Export Trained Models for PETRA Frontend
=================================================
Trains SVR (IFT) and XGBoost (Centrifuge separation) models,
then exports their parameters as JSON so the browser can run
the exact same prediction math in JavaScript.

For SVR, the prediction formula is:
  f(x) = sum( alpha_i * K(x_i, x) ) + b
  where K(x_i, x) = exp( -gamma * ||x_i - x||^2 )

We export: support vectors, dual coefficients, intercept, gamma,
           plus the scaler mean/std so JS can standardize inputs.
"""

import json
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(DATA_DIR, 'petra')
os.makedirs(OUT_DIR, exist_ok=True)

# ─── IFT Model (SVR) ───────────────────────────────────────────────
print("Training IFT SVR model...")
df_ift = pd.read_csv(os.path.join(DATA_DIR, 'data_ift.csv'))
feature_cols = ['temperature_C', 'salt_concentration_ppm', 'API', 'pH', 'viscosity_29C']
X_ift = df_ift[feature_cols].values
y_ift = df_ift['interfacial_tension'].values

scaler_ift = StandardScaler()
X_ift_scaled = scaler_ift.fit_transform(X_ift)

svr = SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.1)
svr.fit(X_ift_scaled, y_ift)

# Extract SVR parameters
gamma_val = svr._gamma  # actual gamma value used by sklearn
support_vectors = svr.support_vectors_  # already in scaled space
dual_coefs = svr.dual_coef_[0]  # shape: (n_support,)
intercept = svr.intercept_[0]

print(f"  SVR trained: {len(support_vectors)} support vectors, gamma={gamma_val:.6f}")

# Verify: predict a test point using our formula vs sklearn
test_x = X_ift_scaled[0:1]
sklearn_pred = svr.predict(test_x)[0]
# Manual prediction
dists = np.sum((support_vectors - test_x) ** 2, axis=1)
K = np.exp(-gamma_val * dists)
manual_pred = np.dot(dual_coefs, K) + intercept
print(f"  Verification: sklearn={sklearn_pred:.4f}, manual={manual_pred:.4f}, diff={abs(sklearn_pred-manual_pred):.8f}")

# ─── Pre-compute IFT surface grids for each training sample ────────
print("Pre-computing IFT prediction surfaces...")
sample_props = {
    'A': {'API': 21, 'pH': 6.5, 'viscosity_29C': 49.0},
    'B': {'API': 39, 'pH': 5.2, 'viscosity_29C': 2.5},
    'D': {'API': 34, 'pH': 7.5, 'viscosity_29C': 6.0},
    'E': {'API': 15, 'pH': 7.6, 'viscosity_29C': 50.5},
}

temp_grid = np.linspace(29, 80, 30)
salt_grid = np.linspace(0.02, 0.10, 30)
surfaces = {}

for sname, props in sample_props.items():
    z = []
    for t in temp_grid:
        row = []
        for s in salt_grid:
            x = np.array([[t, s, props['API'], props['pH'], props['viscosity_29C']]])
            x_sc = scaler_ift.transform(x)
            pred = svr.predict(x_sc)[0]
            row.append(round(float(pred), 3))
        z.append(row)
    surfaces[sname] = z
    print(f"  Surface for sample {sname}: {len(z)}x{len(z[0])}")

# ─── Centrifuge Model (XGBoost) ────────────────────────────────────
print("\nTraining Centrifuge XGBoost model...")
df_cent = pd.read_csv(os.path.join(DATA_DIR, 'data_centrifuge.csv'))
cent_features = ['water_pct_in_emulsion', 'RPM', 'API', 'pH', 'viscosity_29C']
X_cent = df_cent[cent_features].values
y_cent = df_cent['water_separated_pct'].values

scaler_cent = StandardScaler()
X_cent_scaled = scaler_cent.fit_transform(X_cent)

xgb = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1,
                    min_child_weight=2, random_state=42, verbosity=0)
xgb.fit(X_cent_scaled, y_cent)

# For XGBoost, we can't easily export the tree structure for JS.
# Instead, pre-compute a dense lookup grid.
print("Pre-computing centrifuge separation grid...")

rpm_grid = np.linspace(1000, 5000, 20)
water_pct_grid = np.array([9.09, 16.7, 23.1, 28.6])
cent_surfaces = {}

for sname, props in sample_props.items():
    grid = []
    for wpct in water_pct_grid:
        row = []
        for rpm in rpm_grid:
            x = np.array([[wpct, rpm, props['API'], props['pH'], props['viscosity_29C']]])
            x_sc = scaler_cent.transform(x)
            pred = float(xgb.predict(x_sc)[0])
            pred = max(0, min(100, pred))  # clamp to 0-100%
            row.append(round(pred, 2))
        grid.append(row)
    cent_surfaces[sname] = grid
    print(f"  Centrifuge grid for sample {sname}: {len(grid)}x{len(grid[0])}")

# ─── SHAP-like feature contributions ───────────────────────────────
print("\nComputing marginal feature contributions...")
mean_features = X_ift.mean(axis=0)
mean_features_scaled = scaler_ift.transform(mean_features.reshape(1, -1))
base_pred = float(svr.predict(mean_features_scaled)[0])
print(f"  Base prediction (mean features): {base_pred:.3f} dynes/cm")

# For each training data point, compute marginal contributions
# by replacing each feature with its mean and measuring the change
shap_examples = {}
for sname in ['A', 'B', 'D', 'E']:
    row = df_ift[df_ift['sample'] == sname].iloc[0]
    x = np.array([row[f] for f in feature_cols])
    x_scaled = scaler_ift.transform(x.reshape(1, -1))
    full_pred = float(svr.predict(x_scaled)[0])

    contribs = {}
    for i, fname in enumerate(feature_cols):
        x_mod = x.copy()
        x_mod[i] = mean_features[i]
        x_mod_scaled = scaler_ift.transform(x_mod.reshape(1, -1))
        mod_pred = float(svr.predict(x_mod_scaled)[0])
        contribs[fname] = round(full_pred - mod_pred, 3)

    shap_examples[sname] = {
        'prediction': round(full_pred, 3),
        'contributions': contribs,
    }
    print(f"  Sample {sname}: pred={full_pred:.3f}, pH contrib={contribs['pH']:.3f}")

# ─── Build the export JSON ──────────────────────────────────────────
export = {
    'ift_model': {
        'type': 'SVR_RBF',
        'gamma': float(gamma_val),
        'intercept': float(intercept),
        'support_vectors': support_vectors.tolist(),
        'dual_coefficients': dual_coefs.tolist(),
        'scaler_mean': scaler_ift.mean_.tolist(),
        'scaler_std': scaler_ift.scale_.tolist(),
        'feature_names': feature_cols,
        'rmse': 0.395,
        'r2_loocv': 99.60,
    },
    'training_data': {
        'ift': df_ift[feature_cols + ['interfacial_tension', 'sample']].to_dict(orient='records'),
        'centrifuge': df_cent[cent_features + ['water_separated_pct', 'emulsion_volume_ml', 'sample']].to_dict(orient='records'),
    },
    'sample_properties': {
        'A': {'API': 21, 'pH': 6.5, 'viscosity_29C': 49.0, 'density': 0.9275, 'SG': 0.9276, 'classification': 'Heavy'},
        'B': {'API': 39, 'pH': 5.2, 'viscosity_29C': 2.5, 'density': 0.8316, 'SG': 0.8317, 'classification': 'Light'},
        'D': {'API': 34, 'pH': 7.5, 'viscosity_29C': 6.0, 'density': 0.8556, 'SG': 0.8557, 'classification': 'Light-Medium'},
        'E': {'API': 15, 'pH': 7.6, 'viscosity_29C': 50.5, 'density': 0.9634, 'SG': 0.9635, 'classification': 'Heavy'},
    },
    'ift_surfaces': {
        'temp_range': [29, 80],
        'salt_range': [0.02, 0.10],
        'grid_size': 30,
        'surfaces': surfaces,
    },
    'centrifuge_grid': {
        'rpm_range': [1000, 5000],
        'rpm_steps': 20,
        'water_pcts': water_pct_grid.tolist(),
        'grids': cent_surfaces,
    },
    'shap': {
        'base_value': round(base_pred, 3),
        'examples': shap_examples,
        'feature_means': {fname: round(float(mean_features[i]), 4) for i, fname in enumerate(feature_cols)},
    },
    'ranges': {
        'temperature_C': [29, 80],
        'salt_concentration_ppm': [0.0209, 0.1003],
        'API': [15, 39],
        'pH': [5.2, 7.6],
        'viscosity_29C': [2.5, 50.5],
        'ift': [1.1, 23.8],
    },
}

out_path = os.path.join(OUT_DIR, 'model_data.json')
with open(out_path, 'w') as f:
    json.dump(export, f, separators=(',', ':'))

file_size = os.path.getsize(out_path) / 1024
print(f"\nExported to {out_path}")
print(f"File size: {file_size:.1f} KB")
print(f"Support vectors: {len(support_vectors)}")
print(f"IFT surface grids: {len(surfaces)} samples x 30x30")
print(f"Centrifuge grids: {len(cent_surfaces)} samples x 4x20")
print("\nDone. PETRA frontend can now import this JSON for exact SVR predictions in the browser.")
