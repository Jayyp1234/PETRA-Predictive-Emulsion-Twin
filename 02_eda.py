"""
Step 2: Exploratory Data Analysis (EDA)
=======================================
Before training any ML model, we MUST understand our data visually.
This script creates plots that reveal:
  1. How ST/IFT change with temperature for each sample
  2. How salinity affects IFT differently for light vs heavy crudes
  3. The correlation between sample properties (API, pH, etc.) and IFT
  4. The relationship between IFT and centrifuge separation (BS&W link)

WHY EDA MATTERS:
- Identifies patterns the ML model needs to capture
- Reveals anomalies (like Sample B's IFT increasing with temperature)
- Shows which features are most correlated with the target
- Helps us choose the right models and avoid mistakes
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(DATA_DIR, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

# Set publication-quality style
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'figure.dpi': 150,
})

# Load all datasets
df_pure = pd.read_csv(os.path.join(DATA_DIR, 'data_pure_st.csv'))
df_brine = pd.read_csv(os.path.join(DATA_DIR, 'data_brine_st.csv'))
df_ift = pd.read_csv(os.path.join(DATA_DIR, 'data_ift.csv'))
df_emulsion = pd.read_csv(os.path.join(DATA_DIR, 'data_emulsion_st.csv'))
df_centrifuge = pd.read_csv(os.path.join(DATA_DIR, 'data_centrifuge.csv'))

# Color palette for samples
sample_colors = {
    'A': '#e63946', 'B': '#457b9d', 'C': '#2a9d8f',
    'D': '#e9c46a', 'E': '#264653', 'F': '#f4a261'
}

# =============================================================================
# PLOT 1: Pure ST vs Temperature (all samples)
# =============================================================================
# This shows the baseline behaviour: ST decreases with temperature for all.
# Heavy crudes (A, E) have highest ST. Light crudes plateau faster.

print("Plot 1: Pure surface tension vs temperature...")
fig, ax = plt.subplots(figsize=(10, 6))
for sample in df_pure['sample'].unique():
    data = df_pure[df_pure['sample'] == sample]
    label = f"Sample {sample} (API={data['API'].iloc[0]}, {data['classification'].iloc[0]})"
    ax.plot(data['temperature_C'], data['surface_tension'], 'o-',
            color=sample_colors[sample], label=label, linewidth=2, markersize=8)

ax.set_xlabel('Temperature (°C)')
ax.set_ylabel('Surface Tension (dynes/cm)')
ax.set_title('Effect of Temperature on Surface Tension — Pure Crude Samples')
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '01_pure_st_vs_temp.png'))
plt.close()
print("  -> Saved 01_pure_st_vs_temp.png")

# =============================================================================
# PLOT 2: IFT vs Temperature at different salt concentrations (per sample)
# =============================================================================
# This is the MOST IMPORTANT visualization.
# Heavy crudes (A, E): IFT DECREASES with temperature (expected)
# Light crude (B): IFT INCREASES with temperature (anomalous!)

print("Plot 2: IFT vs temperature for each sample...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, sample in enumerate(['A', 'B', 'D', 'E']):
    ax = axes[idx]
    data = df_ift[df_ift['sample'] == sample]
    props = data.iloc[0]

    for salt in data['salt_concentration_ppm'].unique():
        subset = data[data['salt_concentration_ppm'] == salt]
        ax.plot(subset['temperature_C'], subset['interfacial_tension'],
                'o-', label=f'{salt:.4f} ppm', linewidth=1.5, markersize=6)

    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('IFT (dynes/cm)')
    ax.set_title(f"Sample {sample} — API={props['API']}, pH={props['pH']}, {props['classification']}")
    ax.legend(title='Salt Conc.', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('Interfacial Tension vs Temperature at Different Brine Concentrations',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '02_ift_vs_temp_by_sample.png'), bbox_inches='tight')
plt.close()
print("  -> Saved 02_ift_vs_temp_by_sample.png")
print("  NOTE: Sample B shows OPPOSITE trend — IFT increases with temperature!")

# =============================================================================
# PLOT 3: IFT vs Salt Concentration (shows heavy vs light divergence)
# =============================================================================
print("Plot 3: IFT vs salt concentration comparison...")
fig, ax = plt.subplots(figsize=(10, 6))

for sample in ['A', 'B', 'D', 'E']:
    # Plot at 29°C (room temp) to compare samples at same condition
    data = df_ift[(df_ift['sample'] == sample) & (df_ift['temperature_C'] == 29)]
    label = f"Sample {sample} (API={data['API'].iloc[0]})"
    ax.plot(data['salt_concentration_ppm'], data['interfacial_tension'],
            'o-', color=sample_colors[sample], label=label, linewidth=2, markersize=8)

ax.set_xlabel('Salt Concentration (ppm)')
ax.set_ylabel('Interfacial Tension (dynes/cm)')
ax.set_title('IFT vs Salt Concentration at 29°C — All Samples')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '03_ift_vs_salt_at_29C.png'))
plt.close()
print("  -> Saved 03_ift_vs_salt_at_29C.png")
print("  NOTE: Sample E (heaviest) has 4-6x higher IFT than Sample A!")

# =============================================================================
# PLOT 4: Correlation heatmap for IFT dataset
# =============================================================================
# Shows which features are most correlated with IFT
# This helps us understand what the ML model will learn

print("Plot 4: Correlation heatmap for IFT dataset...")
numeric_cols = ['temperature_C', 'salt_concentration_ppm', 'API', 'density',
                'SG', 'pH', 'viscosity_29C', 'interfacial_tension']
corr = df_ift[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, ax=ax, square=True)
ax.set_title('Feature Correlation Matrix — IFT Dataset')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '04_correlation_heatmap.png'))
plt.close()
print("  -> Saved 04_correlation_heatmap.png")

# =============================================================================
# PLOT 5: Centrifuge separation — the BS&W connection
# =============================================================================
# Shows how different crudes resist water separation
# D and E (high IFT) → lowest separation → most stable emulsions

print("Plot 5: Centrifuge separation efficiency...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: Separation % vs RPM for 28.6% water emulsion
ax = axes[0]
for sample in ['A', 'C', 'D', 'E']:
    data = df_centrifuge[(df_centrifuge['sample'] == sample) &
                         (df_centrifuge['water_pct_in_emulsion'] == 28.6)]
    label = f"Sample {sample} (API={data['API'].iloc[0]})"
    ax.plot(data['RPM'], data['water_separated_pct'], 'o-',
            color=sample_colors[sample], label=label, linewidth=2, markersize=8)

ax.set_xlabel('Centrifuge RPM')
ax.set_ylabel('Water Separated (%)')
ax.set_title('Centrifuge Separation at 28.6% Water')
ax.legend()
ax.grid(True, alpha=0.3)

# Right: Separation % at 4000 RPM vs water content
ax = axes[1]
for sample in ['A', 'C', 'D', 'E']:
    data = df_centrifuge[(df_centrifuge['sample'] == sample) &
                         (df_centrifuge['RPM'] == 4000)]
    label = f"Sample {sample}"
    ax.plot(data['water_pct_in_emulsion'], data['water_separated_pct'], 'o-',
            color=sample_colors[sample], label=label, linewidth=2, markersize=8)

ax.set_xlabel('Water in Emulsion (%)')
ax.set_ylabel('Water Separated (%)')
ax.set_title('Separation at 4000 RPM vs Water Content')
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle('Centrifuge Separation Efficiency — BS&W Ground Truth',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '05_centrifuge_separation.png'))
plt.close()
print("  -> Saved 05_centrifuge_separation.png")
print("  NOTE: D and E barely separate even at 4000 RPM — very stable emulsions!")

# =============================================================================
# PLOT 6: API gravity vs mean IFT (cross-sample relationship)
# =============================================================================
print("Plot 6: Sample property relationships with IFT...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Calculate mean IFT per sample
mean_ift = df_ift.groupby('sample').agg({
    'interfacial_tension': 'mean',
    'API': 'first',
    'pH': 'first',
    'viscosity_29C': 'first'
}).reset_index()

# API vs mean IFT
ax = axes[0]
for _, row in mean_ift.iterrows():
    ax.scatter(row['API'], row['interfacial_tension'], s=150,
               color=sample_colors[row['sample']], zorder=5, edgecolors='black')
    ax.annotate(f"  {row['sample']}", (row['API'], row['interfacial_tension']),
                fontsize=11, fontweight='bold')
ax.set_xlabel('API Gravity (°)')
ax.set_ylabel('Mean IFT (dynes/cm)')
ax.set_title('API vs Mean IFT')
ax.grid(True, alpha=0.3)

# pH vs mean IFT
ax = axes[1]
for _, row in mean_ift.iterrows():
    ax.scatter(row['pH'], row['interfacial_tension'], s=150,
               color=sample_colors[row['sample']], zorder=5, edgecolors='black')
    ax.annotate(f"  {row['sample']}", (row['pH'], row['interfacial_tension']),
                fontsize=11, fontweight='bold')
ax.set_xlabel('pH')
ax.set_ylabel('Mean IFT (dynes/cm)')
ax.set_title('pH vs Mean IFT')
ax.grid(True, alpha=0.3)

# Viscosity vs mean IFT
ax = axes[2]
for _, row in mean_ift.iterrows():
    ax.scatter(row['viscosity_29C'], row['interfacial_tension'], s=150,
               color=sample_colors[row['sample']], zorder=5, edgecolors='black')
    ax.annotate(f"  {row['sample']}", (row['viscosity_29C'], row['interfacial_tension']),
                fontsize=11, fontweight='bold')
ax.set_xlabel('Viscosity at 29°C (cp)')
ax.set_ylabel('Mean IFT (dynes/cm)')
ax.set_title('Viscosity vs Mean IFT')
ax.grid(True, alpha=0.3)

plt.suptitle('Sample Properties vs Mean Interfacial Tension', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '06_properties_vs_ift.png'))
plt.close()
print("  -> Saved 06_properties_vs_ift.png")

# =============================================================================
# PLOT 7: Brine ST comparison — Light vs Heavy vs Diesel
# =============================================================================
print("Plot 7: Brine ST comparison across crude types...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for idx, sample in enumerate(['B', 'E', 'F']):
    ax = axes[idx]
    data = df_brine[df_brine['sample'] == sample]
    props = data.iloc[0]

    for temp in data['temperature_C'].unique():
        subset = data[data['temperature_C'] == temp]
        ax.plot(subset['salt_concentration_ppm'], subset['surface_tension'],
                'o-', label=f'{temp}°C', linewidth=1.5, markersize=6)

    ax.set_xlabel('Salt Concentration (ppm)')
    ax.set_ylabel('ST (dynes/cm)')
    ax.set_title(f"Sample {sample} — {props['classification']} (API={props['API']})")
    ax.legend(title='Temp', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('Surface Tension vs Brine Concentration — Light vs Heavy vs Diesel',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '07_brine_st_comparison.png'))
plt.close()
print("  -> Saved 07_brine_st_comparison.png")
print("  NOTE: Diesel (F) shows OPPOSITE trend — ST decreases with salinity!")

# =============================================================================
# PLOT 8: Data distribution overview
# =============================================================================
print("Plot 8: IFT data distribution...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# IFT distribution by sample
ax = axes[0]
for sample in ['A', 'B', 'D', 'E']:
    data = df_ift[df_ift['sample'] == sample]['interfacial_tension']
    ax.hist(data, bins=10, alpha=0.5, label=f'Sample {sample}',
            color=sample_colors[sample], edgecolor='black')
ax.set_xlabel('IFT (dynes/cm)')
ax.set_ylabel('Count')
ax.set_title('IFT Distribution by Sample')
ax.legend()

# IFT vs temperature boxplot
ax = axes[1]
df_ift.boxplot(column='interfacial_tension', by='temperature_C', ax=ax)
ax.set_xlabel('Temperature (°C)')
ax.set_ylabel('IFT (dynes/cm)')
ax.set_title('IFT Distribution by Temperature')
plt.sca(ax)
plt.title('IFT Distribution by Temperature')

# IFT range per sample
ax = axes[2]
stats = df_ift.groupby('sample')['interfacial_tension'].agg(['min', 'max', 'mean'])
for sample in stats.index:
    ax.barh(sample, stats.loc[sample, 'max'] - stats.loc[sample, 'min'],
            left=stats.loc[sample, 'min'], color=sample_colors[sample],
            alpha=0.7, edgecolor='black')
    ax.plot(stats.loc[sample, 'mean'], sample, 'k|', markersize=20, markeredgewidth=2)
ax.set_xlabel('IFT Range (dynes/cm)')
ax.set_title('IFT Range per Sample (| = mean)')

plt.suptitle('Interfacial Tension Data Overview', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, '08_ift_distributions.png'), bbox_inches='tight')
plt.close()
print("  -> Saved 08_ift_distributions.png")

# =============================================================================
# SUMMARY STATISTICS
# =============================================================================
print("\n" + "=" * 60)
print("EDA SUMMARY — KEY FINDINGS")
print("=" * 60)

print("\nIFT Dataset Statistics:")
print(df_ift.describe().round(2).to_string())

print("\nMean IFT by sample:")
for sample in ['A', 'B', 'D', 'E']:
    data = df_ift[df_ift['sample'] == sample]['interfacial_tension']
    print(f"  Sample {sample}: mean={data.mean():.2f}, min={data.min():.1f}, "
          f"max={data.max():.1f}, std={data.std():.2f}")

print("\nCorrelation with IFT:")
for col in ['temperature_C', 'salt_concentration_ppm', 'API', 'pH', 'viscosity_29C', 'density']:
    r = df_ift[col].corr(df_ift['interfacial_tension'])
    print(f"  {col:30s}: r = {r:+.3f}")

print(f"\nAll plots saved to: {PLOT_DIR}")
