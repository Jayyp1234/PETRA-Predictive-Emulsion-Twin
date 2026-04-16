"""
Step 1: Build structured datasets from Dr. Mepaiyeda's experimental data.
=========================================================================
This script creates CSV files from all the experimental tables in the PPTX slides.
Each dataset includes the sample's physical properties so ML models can learn
patterns ACROSS different crude types, not just within one sample.

WHY THIS MATTERS:
- The original RSM models were built per-sample (one model per crude oil)
- By pooling all samples with their properties, ML can learn general relationships
- This is key to building a model that generalizes to NEW crude oil samples
"""

import pandas as pd
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# SAMPLE PROPERTIES (from Slide 21)
# These are the "identity" of each crude oil — they stay constant for a sample
# =============================================================================
sample_properties = {
    'A': {'source': 'Bonny Medium', 'API': 21, 'density': 0.9275, 'viscosity_29C': 49.0,
          'SG': 0.9276, 'pH': 6.5, 'pressure_gradient': 410, 'classification': 'Heavy'},
    'B': {'source': 'Unidentified', 'API': 39, 'density': 0.8316, 'viscosity_29C': 2.5,
          'SG': 0.8317, 'pH': 5.2, 'pressure_gradient': 355, 'classification': 'Light'},
    'C': {'source': 'Unidentified', 'API': 29, 'density': 0.8796, 'viscosity_29C': 6.5,
          'SG': 0.8798, 'pH': 6.2, 'pressure_gradient': 380, 'classification': 'Medium'},
    'D': {'source': 'Etelebu (Benin Fm.)', 'API': 34, 'density': 0.8556, 'viscosity_29C': 6.0,
          'SG': 0.8557, 'pH': 7.5, 'pressure_gradient': 360, 'classification': 'Light-Medium'},
    'E': {'source': 'Inim (Benin Fm.)', 'API': 15, 'density': 0.9634, 'viscosity_29C': 50.5,
          'SG': 0.9635, 'pH': 7.6, 'pressure_gradient': 470, 'classification': 'Heavy'},
    'F': {'source': 'African Petroleum', 'API': 32, 'density': 0.8675, 'viscosity_29C': 4.0,
          'SG': 0.8676, 'pH': 7.4, 'pressure_gradient': 375, 'classification': 'Diesel'},
}

# =============================================================================
# DATASET 1: Pure crude ST and viscosity vs temperature (Slide 23)
# =============================================================================
# What: Surface tension and viscosity measured at 5 temperatures for all 6 samples
# Why: Establishes baseline ST behaviour without any additives

print("Building Dataset 1: Pure crude ST vs temperature...")

temps = [29, 40, 60, 70, 80]

# ST values (dynes/cm) — from Slide 23 table
st_data = {
    'A': [33.4, 31.9, 30.5, 29.9, 29.5],
    'B': [29.5, 27.6, 26.6, 25.9, 25.8],
    'C': [29.3, 27.3, 27.1, 26.3, 25.4],
    'D': [28.5, 26.1, 25.5, 24.5, 24.1],
    'E': [34.2, 31.8, 31.0, 30.8, 30.3],
    'F': [32.3, 29.7, 28.4, 27.7, 26.8],
}

# Viscosity values (cp) — from Slide 23 table
visc_data = {
    'A': [49.0, 18.0, 14.0, 10.0, 9.0],
    'B': [3.0, 2.5, 2.0, 1.5, 1.0],
    'C': [6.5, 4.0, 3.0, 3.0, 3.0],
    'D': [6.0, 5.0, 3.5, 3.5, 3.5],
    'E': [50.5, 16.0, 14.0, 13.5, 9.0],
    'F': [4.0, 3.5, 2.0, 1.5, 1.5],
}

rows = []
for sample in st_data:
    props = sample_properties[sample]
    for i, temp in enumerate(temps):
        rows.append({
            'sample': sample,
            'temperature_C': temp,
            'surface_tension': st_data[sample][i],
            'viscosity_cp': visc_data[sample][i],
            'API': props['API'],
            'density': props['density'],
            'SG': props['SG'],
            'pH': props['pH'],
            'viscosity_29C': props['viscosity_29C'],
            'classification': props['classification'],
        })

df1 = pd.DataFrame(rows)
df1.to_csv(os.path.join(OUTPUT_DIR, 'data_pure_st.csv'), index=False)
print(f"  -> {len(df1)} rows saved to data_pure_st.csv")
print(f"  -> Samples: {df1['sample'].unique()}")
print(f"  -> Columns: {list(df1.columns)}")

# =============================================================================
# DATASET 2: Crude + Brine ST (Slides 33, 36, 39)
# =============================================================================
# What: ST measured when crude is mixed with brine at varying temp & salt conc.
# Why: Shows how salinity affects surface tension — key for emulsion prediction
# Available for samples B, E, F only

print("\nBuilding Dataset 2: Crude+brine ST...")

brine_st_data = {
    # Sample B (Slide 33) — Light crude, 39° API
    'B': {
        'salt_concs': [0.0202, 0.0403, 0.0602, 0.0804, 0.1003],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [30.1, 30.9, 31.1, 31.5, 31.6],  # 29°C
            [29.6, 29.9, 30.3, 31.0, 31.1],  # 40°C
            [28.5, 29.0, 29.2, 30.2, 30.3],  # 60°C
            [28.2, 28.3, 28.6, 28.9, 29.1],  # 70°C
            [27.5, 27.7, 27.8, 28.0, 28.3],  # 80°C
        ]
    },
    # Sample E (Slide 36) — Heavy crude, 15° API
    'E': {
        'salt_concs': [0.0202, 0.0403, 0.0602, 0.0804, 0.1003],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [32.8, 32.9, 33.3, 33.5, 33.8],
            [32.1, 32.4, 32.8, 33.1, 33.3],
            [31.0, 31.5, 31.8, 32.0, 32.5],
            [30.1, 30.4, 30.5, 30.7, 31.2],
            [29.2, 29.4, 29.7, 30.0, 30.2],
        ]
    },
    # Sample F - Diesel (Slide 39) — Refined, 32° API
    'F': {
        'salt_concs': [0.0202, 0.0403, 0.0602, 0.0804, 0.1003],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [33.8, 33.6, 33.6, 33.1, 32.7],
            [31.8, 31.8, 31.8, 31.8, 31.7],
            [31.4, 31.3, 31.2, 31.1, 30.8],
            [30.1, 30.1, 29.8, 29.7, 29.6],
            [29.6, 29.5, 29.5, 29.5, 29.4],
        ]
    },
}

rows = []
for sample, data in brine_st_data.items():
    props = sample_properties[sample]
    for t_idx, temp in enumerate(data['temps']):
        for s_idx, salt in enumerate(data['salt_concs']):
            rows.append({
                'sample': sample,
                'temperature_C': temp,
                'salt_concentration_ppm': salt,
                'surface_tension': data['values'][t_idx][s_idx],
                'API': props['API'],
                'density': props['density'],
                'SG': props['SG'],
                'pH': props['pH'],
                'viscosity_29C': props['viscosity_29C'],
                'classification': props['classification'],
            })

df2 = pd.DataFrame(rows)
df2.to_csv(os.path.join(OUTPUT_DIR, 'data_brine_st.csv'), index=False)
print(f"  -> {len(df2)} rows saved to data_brine_st.csv")
print(f"  -> Samples: {df2['sample'].unique()}")

# =============================================================================
# DATASET 3: Interfacial Tension — crude/brine (Slides 45, 48, 51, 54)
# =============================================================================
# What: IFT measured at the crude oil/brine boundary at varying temp & salt conc.
# Why: THIS IS THE CORE DATASET — IFT directly predicts emulsion tightness & BS&W
# Available for samples A, B, D, E

print("\nBuilding Dataset 3: Crude/brine IFT (the core dataset)...")

ift_data = {
    # Sample A (Slide 45) — Heavy, 21° API
    'A': {
        'salt_concs': [0.0209, 0.0402, 0.0603, 0.0801, 0.1003],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [5.8, 5.2, 3.6, 3.4, 3.2],    # 29°C
            [2.9, 2.8, 2.6, 2.4, 2.2],    # 40°C
            [2.8, 2.6, 2.4, 2.2, 2.0],    # 60°C
            [2.3, 2.2, 2.0, 1.9, 1.7],    # 70°C
            [1.9, 1.7, 1.3, 1.2, 1.1],    # 80°C
        ]
    },
    # Sample B (Slide 48) — Light, 39° API — ANOMALOUS (IFT increases with temp!)
    'B': {
        'salt_concs': [0.0209, 0.0404, 0.0603, 0.0801, 0.1003],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [4.2, 3.8, 3.1, 2.3, 1.8],    # 29°C
            [4.5, 4.1, 3.6, 2.9, 2.2],    # 40°C
            [5.7, 4.8, 4.4, 3.7, 2.8],    # 60°C
            [7.5, 5.2, 4.6, 4.1, 3.2],    # 70°C
            [8.3, 5.6, 5.1, 4.5, 3.6],    # 80°C
        ]
    },
    # Sample D (Slide 51) — Light-Medium, 34° API
    'D': {
        'salt_concs': [0.0209, 0.0404, 0.0603, 0.0801, 0.1003],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [14.8, 12.1, 10.6, 9.3, 7.2],   # 29°C
            [12.2, 10.1, 9.8, 8.8, 6.9],    # 40°C
            [9.9, 9.8, 9.5, 8.5, 6.5],      # 60°C
            [9.8, 9.7, 9.4, 7.8, 6.1],      # 70°C
            [9.6, 9.4, 9.2, 7.6, 5.9],      # 80°C
        ]
    },
    # Sample E (Slide 54) — Heavy, 15° API — HIGHEST IFT values
    'E': {
        'salt_concs': [0.0209, 0.0404, 0.0603, 0.0801, 0.1003],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [23.8, 22.3, 20.5, 19.2, 18.6],  # 29°C
            [21.5, 20.6, 18.5, 16.8, 16.4],  # 40°C
            [19.7, 18.8, 17.2, 16.2, 14.9],  # 60°C
            [18.7, 17.4, 17.1, 15.7, 14.7],  # 70°C
            [17.7, 16.6, 16.3, 14.5, 14.3],  # 80°C
        ]
    },
}

rows = []
for sample, data in ift_data.items():
    props = sample_properties[sample]
    for t_idx, temp in enumerate(data['temps']):
        for s_idx, salt in enumerate(data['salt_concs']):
            rows.append({
                'sample': sample,
                'temperature_C': temp,
                'salt_concentration_ppm': salt,
                'interfacial_tension': data['values'][t_idx][s_idx],
                'API': props['API'],
                'density': props['density'],
                'SG': props['SG'],
                'pH': props['pH'],
                'viscosity_29C': props['viscosity_29C'],
                'classification': props['classification'],
            })

df3 = pd.DataFrame(rows)
df3.to_csv(os.path.join(OUTPUT_DIR, 'data_ift.csv'), index=False)
print(f"  -> {len(df3)} rows saved to data_ift.csv")
print(f"  -> Samples: {df3['sample'].unique()}")

# =============================================================================
# DATASET 4: Emulsion ST — water-in-oil (Slides 60, 63, 66)
# =============================================================================
# What: ST of crude oil emulsions at varying water percentages and temperatures
# Why: Links water content to emulsion surface properties
# Available for samples A, B, D

print("\nBuilding Dataset 4: Emulsion ST (water-in-oil)...")

emulsion_st_data = {
    # Sample A (Slide 60)
    'A': {
        'water_pcts': [9.09, 16.67, 23.08, 28.57],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [31.7, 33.5, 34.9, 36.1],  # 29°C
            [31.2, 31.9, 32.8, 33.1],  # 40°C
            [30.8, 31.4, 32.5, 32.7],  # 60°C
            [30.4, 30.9, 31.7, 32.1],  # 70°C
            [29.7, 30.4, 31.1, 31.6],  # 80°C
        ]
    },
    # Sample B (Slide 63)
    'B': {
        'water_pcts': [9.09, 16.67, 23.08, 28.57],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [30.1, 30.9, 31.5, 32.5],
            [29.4, 29.9, 30.6, 31.3],
            [27.9, 27.9, 28.7, 29.2],
            [26.6, 27.3, 27.6, 28.3],
            [26.1, 26.4, 26.9, 27.2],
        ]
    },
    # Sample D (Slide 66)
    'D': {
        'water_pcts': [9.09, 16.67, 23.08, 28.57],
        'temps': [29, 40, 60, 70, 80],
        'values': [
            [30.1, 31.0, 31.4, 33.9],
            [29.3, 30.4, 30.7, 31.1],
            [28.4, 29.1, 29.4, 30.2],
            [28.1, 28.2, 28.7, 28.8],
            [27.3, 27.7, 28.1, 28.4],
        ]
    },
}

rows = []
for sample, data in emulsion_st_data.items():
    props = sample_properties[sample]
    for t_idx, temp in enumerate(data['temps']):
        for w_idx, water_pct in enumerate(data['water_pcts']):
            rows.append({
                'sample': sample,
                'temperature_C': temp,
                'water_pct': water_pct,
                'emulsion_surface_tension': data['values'][t_idx][w_idx],
                'API': props['API'],
                'density': props['density'],
                'SG': props['SG'],
                'pH': props['pH'],
                'viscosity_29C': props['viscosity_29C'],
                'classification': props['classification'],
            })

df4 = pd.DataFrame(rows)
df4.to_csv(os.path.join(OUTPUT_DIR, 'data_emulsion_st.csv'), index=False)
print(f"  -> {len(df4)} rows saved to data_emulsion_st.csv")
print(f"  -> Samples: {df4['sample'].unique()}")

# =============================================================================
# DATASET 5: Centrifuge separation data (Slides 72, 75, 78, 81)
# =============================================================================
# What: Volume/percentage of water separated from emulsion by centrifuge at
#       different RPMs. This is the ACTUAL BS&W measurement (ground truth).
# Why: Connects IFT → emulsion stability → actual water separation

print("\nBuilding Dataset 5: Centrifuge separation (BS&W ground truth)...")

centrifuge_data = {
    # Sample A (Slide 72)
    'A': {
        'emulsion_volumes': [110, 120, 130, 140],
        'water_pcts': [9.09, 16.7, 23.1, 28.6],
        'rpms': [2000, 3000, 4000],
        'vol_separated': [
            [2.20, 5.50, 6.60],    # 9.09% water
            [3.00, 8.40, 11.40],   # 16.7% water
            [3.90, 14.30, 20.80],  # 23.1% water
            [4.90, 16.80, 30.80],  # 28.6% water
        ],
        'pct_separated': [
            [22.0, 55.0, 66.0],
            [15.0, 42.0, 57.0],
            [13.0, 47.7, 69.3],
            [12.3, 42.0, 77.0],
        ]
    },
    # Sample C (Slide 75)
    'C': {
        'emulsion_volumes': [110, 120, 130, 140],
        'water_pcts': [9.09, 16.7, 23.1, 28.6],
        'rpms': [2000, 3000, 4000],
        'vol_separated': [
            [1.10, 2.75, 8.80],
            [2.40, 4.20, 18.0],
            [3.64, 5.20, 27.3],
            [4.90, 7.28, 35.0],
        ],
        'pct_separated': [
            [11.0, 27.5, 88.0],
            [12.0, 21.0, 90.0],
            [12.1, 17.3, 91.0],
            [12.3, 18.2, 87.5],
        ]
    },
    # Sample D (Slide 78)
    'D': {
        'emulsion_volumes': [110, 120, 130, 140],
        'water_pcts': [9.09, 16.7, 23.1, 28.6],
        'rpms': [2000, 3000, 4000],
        'vol_separated': [
            [0.55, 0.88, 2.20],
            [0.84, 1.20, 3.00],
            [1.30, 1.95, 3.64],
            [2.80, 4.20, 6.30],
        ],
        'pct_separated': [
            [5.5, 8.0, 22.0],
            [4.2, 6.0, 15.0],
            [4.3, 6.5, 12.1],
            [7.0, 10.5, 15.8],
        ]
    },
    # Sample E (Slide 81)
    'E': {
        'emulsion_volumes': [110, 120, 130, 140],
        'water_pcts': [9.09, 16.7, 23.1, 28.6],
        'rpms': [2000, 3000, 4000],
        'vol_separated': [
            [1.65, 2.75, 3.30],
            [2.40, 3.60, 4.80],
            [3.38, 4.55, 5.85],
            [4.90, 5.60, 7.00],
        ],
        'pct_separated': [
            [16.5, 27.5, 33.0],
            [12.0, 18.0, 24.0],
            [11.2, 15.2, 19.5],
            [12.3, 14.0, 17.5],
        ]
    },
}

rows = []
for sample, data in centrifuge_data.items():
    props = sample_properties[sample]
    for w_idx, water_pct in enumerate(data['water_pcts']):
        for r_idx, rpm in enumerate(data['rpms']):
            rows.append({
                'sample': sample,
                'emulsion_volume_ml': data['emulsion_volumes'][w_idx],
                'water_pct_in_emulsion': water_pct,
                'RPM': rpm,
                'water_separated_ml': data['vol_separated'][w_idx][r_idx],
                'water_separated_pct': data['pct_separated'][w_idx][r_idx],
                'API': props['API'],
                'density': props['density'],
                'SG': props['SG'],
                'pH': props['pH'],
                'viscosity_29C': props['viscosity_29C'],
                'classification': props['classification'],
            })

df5 = pd.DataFrame(rows)
df5.to_csv(os.path.join(OUTPUT_DIR, 'data_centrifuge.csv'), index=False)
print(f"  -> {len(df5)} rows saved to data_centrifuge.csv")
print(f"  -> Samples: {df5['sample'].unique()}")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("DATASET SUMMARY")
print("=" * 60)
datasets = {
    'data_pure_st.csv': df1,
    'data_brine_st.csv': df2,
    'data_ift.csv': df3,
    'data_emulsion_st.csv': df4,
    'data_centrifuge.csv': df5,
}
total = 0
for name, df in datasets.items():
    print(f"  {name:25s} -> {len(df):4d} rows x {len(df.columns):2d} columns")
    total += len(df)
print(f"  {'TOTAL':25s} -> {total:4d} data points")
print("\nAll datasets saved to:", OUTPUT_DIR)
