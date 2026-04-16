# PETRA — Predictive Emulsion Twin for Real-time Analysis
## Design Specification for UI/UX Implementation

---

## Product Definition

PETRA is a laboratory-grade software tool for predicting interfacial tension (IFT) and Basic Sediment & Water (BS&W) in crude oil emulsions. It replaces the bottle test method — a slow, expensive, lab-dependent process — with real-time predictions from machine learning models trained on experimental tensiometer and centrifuge data from Niger Delta crude oils.

This is not a visualization dashboard. It is a **prediction instrument** — equivalent in function to a physical tensiometer or centrifuge, but computational. It should look and feel like professional laboratory software: precise, information-dense, zero decoration, zero ambiguity.

**Target users:** Petroleum engineers, production chemists, reservoir engineers, and laboratory technicians working in crude oil processing facilities, flow stations, and research labs.

**Deployment:** Browser-based web application. Must run on lab workstations (Windows/Mac), field tablets, and standard monitors. No installation required.

---

## Design Principles

1. **Instrument-grade accuracy.** Every number shown must include units. Every prediction must include a confidence indicator. Every axis must be labeled with physical units.

2. **No decoration.** No gradients for aesthetics. No rounded corners for style. No animations that don't communicate physics. Every visual element must encode data or indicate system state.

3. **Dark field standard.** Laboratory optical instruments (microscopes, spectrometers, tensiometers) use dark backgrounds to reduce eye fatigue during extended measurement sessions. PETRA follows this convention. Background: near-black (#0A0E17). Text: high-contrast off-white (#E8ECF1). Accent: instrument-standard amber (#F5A623) for active readings and teal (#00B4D8) for reference values.

4. **Information density.** Lab technicians need all relevant data visible simultaneously. No hidden panels. No scroll-to-reveal. The critical path — input crude properties, see IFT prediction, see BS&W estimate — must be completable in a single viewport.

5. **Physical fidelity.** The emulsion visualization must represent actual physics: droplet size distributions follow log-normal distributions (typical for crude oil emulsions), coalescence rates follow the film drainage model, separation under centrifugal force follows Stokes' law modified for hindered settling. No cartoon physics.

---

## Color System

| Element | Hex | Usage |
|---|---|---|
| Background (primary) | #0A0E17 | Main canvas |
| Background (panel) | #111827 | Card/panel backgrounds |
| Background (elevated) | #1A2332 | Active panels, input areas |
| Border (subtle) | #2A3444 | Panel separators |
| Border (active) | #3B82F6 | Selected/focused elements |
| Text (primary) | #E8ECF1 | Labels, values, headings |
| Text (secondary) | #8896A7 | Units, descriptions, axis labels |
| Reading (live) | #F5A623 | Active measurement values, ML predictions |
| Reading (reference) | #00B4D8 | RSM baseline values, literature reference values |
| Reading (alert) | #EF4444 | Out-of-range warnings, high BS&W |
| Reading (normal) | #22C55E | Within-spec values, good separation |
| Crude oil (visual) | #2C1810 to #8B6914 | Gradient from heavy (dark) to light (amber) crude |
| Water (visual) | #1E40AF to #3B82F6 | Brine/water phase in separation views |
| Interface film (visual) | #F59E0B at 40% opacity | Interfacial film around droplets |

---

## Typography

| Element | Font | Size | Weight |
|---|---|---|---|
| Panel title | JetBrains Mono | 11px | 600 (semibold) |
| Measurement value | JetBrains Mono | 28px | 700 (bold) |
| Unit label | JetBrains Mono | 12px | 400 (regular) |
| Axis label | Inter | 11px | 500 (medium) |
| Body text | Inter | 13px | 400 (regular) |
| Input label | Inter | 11px | 500 (medium), uppercase, letter-spacing 0.5px |

Monospace font for all numerical readings (JetBrains Mono). This prevents digit-width jitter when values update in real time. Proportional font (Inter) for descriptive text only.

---

## Screen 1: CRUDE OIL CHARACTERIZATION

**Purpose:** User inputs crude oil properties. System validates inputs against physical constraints and displays the crude oil's position in the Niger Delta property space.

### Layout (single viewport, no scroll)

```
┌─────────────────────────────────────────────────────────────────┐
│  PETRA v0.1    [Crude Characterization]  [IFT Prediction]       │
│               [Emulsion Analysis]  [Separation Forecast]        │
├──────────────────────┬──────────────────────────────────────────┤
│                      │                                          │
│  CRUDE OIL INPUT     │  PROPERTY SPACE MAP                      │
│                      │                                          │
│  Sample ID: ________ │  (scatter plot: API vs pH)               │
│  Source field: ______ │  x-axis: API Gravity (°)  range 10-50   │
│                      │  y-axis: pH               range 4-9      │
│  ┌────────────────┐  │  dot size: viscosity (cp)                │
│  │ API Gravity     │  │  dot color: crude classification         │
│  │ [    21.0    ]° │  │                                          │
│  │ range: 10-55    │  │  Training samples (A,B,D,E) shown as     │
│  └────────────────┘  │  labeled fixed points.                    │
│                      │  User's input shown as a pulsing dot.     │
│  ┌────────────────┐  │  Gray shaded region = "interpolation      │
│  │ pH              │  │  zone" where model is reliable.           │
│  │ [    6.5     ]  │  │  Outside = "extrapolation zone" with      │
│  │ range: 4.0-9.0  │  │  warning indicator.                      │
│  └────────────────┘  │                                          │
│                      ├──────────────────────────────────────────┤
│  ┌────────────────┐  │                                          │
│  │ Viscosity @29°C │  │  CRUDE CLASSIFICATION                    │
│  │ [   49.0    ] cp│  │                                          │
│  │ range: 1-200    │  │  Classification: HEAVY CRUDE             │
│  └────────────────┘  │  Estimated SG: 0.9275                    │
│                      │  Estimated Density: 927.5 kg/m³           │
│  ┌────────────────┐  │  Pressure Gradient: ~410 psi/1000ft      │
│  │ Temperature     │  │                                          │
│  │ [   29.0    ] °C│  │  Model Status:                           │
│  │ range: 20-100   │  │  ● INTERPOLATION (green)                 │
│  └────────────────┘  │    or                                     │
│                      │  ● EXTRAPOLATION — REDUCED CONFIDENCE     │
│  ┌────────────────┐  │    (amber, with distance metric)          │
│  │ Brine Conc.     │  │                                          │
│  │ [ 0.0500   ] ppm│  │  Nearest training sample: Sample A       │
│  │ range: 0.01-0.15│  │  Euclidean distance in feature space:    │
│  └────────────────┘  │  0.34 (normalized)                        │
│                      │                                          │
│  [ PREDICT IFT → ]  │                                          │
│                      │                                          │
└──────────────────────┴──────────────────────────────────────────┘
```

### Input Validation Rules (physics constraints)

- API Gravity: must be 10-55° (below 10 is bitumen, above 55 is condensate — outside scope)
- pH: must be 4.0-9.0 (crude oil pH range per ASTM D4739)
- Viscosity at 29°C: must be 0.5-500 cp (below 0.5 is gas condensate, above 500 requires heated measurement)
- Temperature: must be 20-100°C (below 20°C wax precipitation dominates; above 100°C requires pressurized equipment — DuNoüy tensiometer limit)
- Brine concentration: must be 0.01-0.15 ppm (matching experimental range; display warning if user enters values outside training data range of 0.02-0.10 ppm)

### Interpolation/Extrapolation Detection

Calculate the Euclidean distance from the user's input to the convex hull of the training data in normalized feature space. If the point falls outside the convex hull, display an amber warning: "Input outside training data range. Predictions may be unreliable." Show which specific feature(s) are out of range.

This is critical for lab use — a technician must know when to trust the prediction and when to run a physical measurement instead.

---

## Screen 2: IFT PREDICTION ENGINE

**Purpose:** Display the ML model's interfacial tension prediction with full context — the predicted value, its uncertainty, comparison with RSM, and the prediction surface across temperature and brine concentration.

### Layout

```
┌─────────────────────────────────────────────────────────────────┐
│  PETRA v0.1    [Crude Characterization]  [IFT Prediction]       │
│               [Emulsion Analysis]  [Separation Forecast]        │
├──────────┬───────────────────────────┬──────────────────────────┤
│          │                           │                          │
│  PRIMARY │   IFT RESPONSE SURFACE    │  MODEL COMPARISON        │
│  READING │                           │                          │
│          │   (3D surface plot)        │  ML Prediction (SVR):    │
│  IFT     │   x: Temperature (°C)     │  ┌──────────────────┐   │
│          │      29 ——————— 80         │  │    4.24          │   │
│  4.24    │   y: Brine Conc. (ppm)    │  │    dynes/cm      │   │
│ dynes/cm │      0.02 ———— 0.10       │  └──────────────────┘   │
│          │   z: IFT (dynes/cm)       │  Model: SVR (RBF kernel) │
│  ±0.39   │      colored by IFT value │  LOOCV R²: 99.60%       │
│ (RMSE)   │                           │                          │
│          │   Current operating point  │  RSM Prediction:         │
│          │   shown as a white sphere  │  ┌──────────────────┐   │
│          │   on the surface.          │  │    4.18          │   │
│          │                           │  │    dynes/cm      │   │
│          │   User can rotate/zoom    │  └──────────────────┘   │
│          │   the surface.            │  Model: Quadratic RSM    │
│          │                           │  R²: 87.28% (Sample A)  │
│          │   Actual experimental      │                          │
│          │   data points shown as    │  Deviation: 0.06 dynes/cm│
│          │   small spheres on the    │  (1.4% relative)         │
│          │   surface. Color matches  │                          │
├──────────┤   the surface color at    ├──────────────────────────┤
│          │   that IFT value.         │                          │
│ EMULSION │                           │  FEATURE CONTRIBUTIONS   │
│ STABILITY│   If experimental point   │  (SHAP waterfall for     │
│ INDEX    │   deviates from surface,  │   this specific input)   │
│          │   it floats above/below   │                          │
│  0.73    │   — visually showing      │  Base value: 8.47        │
│ (scale   │   prediction error.       │  pH (6.5):     -3.21    │
│  0-1)    │                           │  API (21):     -1.58    │
│          │                           │  Visc (49):    +0.42    │
│ MODERATE │                           │  Salt (0.05):  -0.12    │
│          │                           │  Temp (29):    +0.26    │
│          │                           │  ─────────────────────   │
│          │                           │  Prediction:   4.24     │
│          │                           │                          │
└──────────┴───────────────────────────┴──────────────────────────┘
```

### IFT Response Surface — Technical Requirements

The 3D surface is generated by:
1. Holding API, pH, viscosity constant at the user's input values
2. Varying temperature from 29°C to 80°C (x-axis, 50 steps)
3. Varying brine concentration from 0.02 to 0.10 ppm (y-axis, 50 steps)
4. Predicting IFT at each (temperature, brine) combination using the SVR model
5. Rendering a 2500-point surface colored by IFT value

Color mapping for the surface:
- IFT < 3 dynes/cm: deep blue (#1E40AF) — very low tension, unstable emulsion
- IFT 3-8 dynes/cm: teal (#0891B2) — moderate tension
- IFT 8-15 dynes/cm: amber (#F59E0B) — elevated tension, stable emulsion
- IFT > 15 dynes/cm: red (#DC2626) — very high tension, extremely stable emulsion

The user's current operating point (their input temperature and brine concentration) is rendered as a white sphere sitting on the surface. As the user changes temperature or brine inputs on Screen 1, this sphere glides across the surface and the primary reading updates.

### Emulsion Stability Index (ESI)

A derived metric calculated from the predicted IFT:

```
ESI = (IFT_predicted - IFT_min) / (IFT_max - IFT_min)
```

Where IFT_min = 1.1 dynes/cm (lowest in training data — Sample A at 80°C, 0.1003 ppm) and IFT_max = 23.8 dynes/cm (highest — Sample E at 29°C, 0.0209 ppm).

ESI ranges from 0.0 (least stable emulsion, easiest separation) to 1.0 (most stable, hardest to break).

Display as a vertical bar gauge:
- 0.0 - 0.25: Green (#22C55E), label "LOW — Easy Separation"
- 0.25 - 0.50: Yellow (#EAB308), label "MODERATE"
- 0.50 - 0.75: Orange (#F97316), label "HIGH — Resistant Emulsion"
- 0.75 - 1.00: Red (#DC2626), label "VERY HIGH — Requires Treatment"

### SHAP Waterfall

This panel shows exactly WHY the model predicted the value it did, broken down by each input feature. Uses the same SHAP (SHapley Additive exPlanations) values computed in our analysis. This is critical for trust — a lab technician needs to understand what's driving the prediction, not just accept a number.

The waterfall starts from the base value (mean IFT across all training data = 8.47 dynes/cm) and shows how each feature pushes the prediction up or down:
- Red bars: features that increase IFT (push toward stable emulsion)
- Blue bars: features that decrease IFT (push toward easy separation)

---

## Screen 3: EMULSION ANALYSIS

**Purpose:** Visualize the predicted emulsion behavior — droplet stability, film characteristics, and comparison across crude oil types. This is the physics-accurate simulation view.

### Layout

```
┌─────────────────────────────────────────────────────────────────┐
│  PETRA v0.1    [Crude Characterization]  [IFT Prediction]       │
│               [Emulsion Analysis]  [Separation Forecast]        │
├─────────────────────────────────┬───────────────────────────────┤
│                                 │                               │
│  EMULSION STATE VISUALIZATION   │  EMULSION PROPERTIES          │
│                                 │                               │
│  (2D cross-section view of a    │  Predicted IFT:               │
│   100ml graduated cylinder      │     4.24 dynes/cm             │
│   containing the emulsion)      │                               │
│                                 │  Film Rigidity:               │
│  The cylinder is rendered as    │     LOW (pH < 7.0)            │
│  a transparent vessel with:     │                               │
│                                 │  Emulsion Type:               │
│  - Oil phase (continuous):      │     Water-in-Oil (W/O)        │
│    colored by API gravity       │                               │
│    (dark for heavy, amber       │  Estimated Droplet            │
│    for light)                   │  Characteristics:              │
│                                 │     Mean diameter: ~15 μm     │
│  - Water droplets (dispersed):  │     Distribution: log-normal  │
│    blue circles of varying      │     Sauter mean: ~22 μm      │
│    size following log-normal    │                               │
│    distribution                 │  Water Content:               │
│                                 │     [slider: 0-40%]           │
│  - Interfacial films:           │     Current: 16.67%           │
│    thin amber rings around      │                               │
│    each droplet, thickness      │  Film Drainage Model:         │
│    proportional to IFT          │     τ_drain = 3πμR²/(2F_vdw) │
│                                 │     Estimated: 45 seconds     │
│  Droplet behavior:              │     (time for film between    │
│  - At LOW IFT: droplets shown   │      two approaching droplets │
│    with thin films, some pairs  │      to thin and rupture)     │
│    merging (coalescence         │                               │
│    events indicated by brief    │  Coalescence Rate:            │
│    flash at merge point)        │     HIGH (ESI < 0.25)         │
│  - At HIGH IFT: droplets with   │                               │
│    thick films, uniform         ├───────────────────────────────┤
│    spacing, no coalescence      │                               │
│                                 │  CRUDE OIL COMPARISON         │
│  The droplet count and sizes    │                               │
│  update based on water %.       │  (horizontal bar chart)       │
│  Film thickness updates based   │  Shows predicted IFT for      │
│  on predicted IFT.              │  current conditions across    │
│                                 │  all training samples:        │
│  This is NOT a molecular        │                               │
│  dynamics simulation. It is     │  A (API=21): ████░░  4.2     │
│  a schematic representation     │  B (API=39): ██████░ 6.1     │
│  with quantitative accuracy     │  D (API=34): █████████ 10.8  │
│  in the aggregate properties    │  E (API=15): █████████████ 20.9│
│  (droplet count, size dist.,    │  User input: ████░░  4.2     │
│  coalescence rate).             │                               │
│                                 │  (All at same temp/brine)     │
│                                 │                               │
└─────────────────────────────────┴───────────────────────────────┘
```

### Droplet Physics Model

The emulsion visualization is schematic but quantitatively grounded:

**Droplet count:** For a 100ml emulsion at X% water content, the number of droplets displayed is proportional to water volume divided by mean droplet volume. We assume mean droplet diameter of 10-50 μm (typical for crude oil W/O emulsions per Kokal, 2005).

**Droplet size distribution:** Log-normal with geometric mean diameter d_g and geometric standard deviation σ_g. These are estimated from crude oil type:
- Heavy crude (API < 25): d_g = 10 μm, σ_g = 1.8 (small, uniform droplets — tight emulsion)
- Medium crude (API 25-35): d_g = 20 μm, σ_g = 2.2
- Light crude (API > 35): d_g = 35 μm, σ_g = 2.5 (larger, varied droplets — looser emulsion)

**Film thickness visualization:** The amber ring around each droplet has visual thickness proportional to predicted IFT normalized to the training range. At IFT = 1.1 (minimum), ring is 1px. At IFT = 23.8 (maximum), ring is 4px.

**Coalescence animation:** When ESI < 0.3, randomly selected adjacent droplet pairs merge at a rate proportional to (1 - ESI). The merge animation takes 0.5 seconds: two droplets approach, films thin (rings fade), droplets touch and merge into one larger droplet (volume-conserving: r_new = (r1³ + r2³)^(1/3)). A brief white flash at the merge point indicates film rupture.

**Film drainage time** is estimated from the Reynolds film drainage model:
```
τ_drain = 3πμR² / (2·A_H / (6πh_cr²))
```
Where μ is the continuous phase viscosity, R is the droplet radius, A_H is the Hamaker constant (~5×10⁻²¹ J for crude oil systems), and h_cr is the critical film thickness (~30 nm). This is a rough estimate but physically grounded.

---

## Screen 4: SEPARATION FORECAST

**Purpose:** Predict centrifuge or gravity separation performance. This is the final output — the BS&W estimate that replaces the bottle test.

### Layout

```
┌─────────────────────────────────────────────────────────────────┐
│  PETRA v0.1    [Crude Characterization]  [IFT Prediction]       │
│               [Emulsion Analysis]  [Separation Forecast]        │
├──────────────────────┬──────────────────────────────────────────┤
│                      │                                          │
│  SEPARATION          │  SEPARATION PERFORMANCE CURVES           │
│  PARAMETERS          │                                          │
│                      │  (line chart)                             │
│  Method:             │  x-axis: Centrifuge RPM (1000-5000)      │
│  ○ Centrifuge        │  y-axis: Water Separated (%)             │
│  ○ Gravity           │                                          │
│                      │  Four curves shown:                       │
│  RPM:                │  - At 9.09% water (lightest emulsion)    │
│  [  4000  ] RPM      │  - At 16.67% water                       │
│  range: 1000-6000    │  - At 23.08% water                       │
│  (gravity: N/A)      │  - At 28.57% water (tightest emulsion)  │
│                      │                                          │
│  Water in Emulsion:  │  Actual experimental data points         │
│  [ 28.57  ] %        │  overlaid as circles for validation.     │
│  range: 5-40         │                                          │
│                      │  Current operating point (user's RPM     │
│  Emulsion Volume:    │  and water %) shown as a crosshair.      │
│  [  140   ] mL       │                                          │
│  range: 50-500       │                                          │
│                      ├──────────────────────────────────────────┤
│                      │                                          │
├──────────────────────┤  BS&W FORECAST                           │
│                      │                                          │
│  PREDICTED           │  ┌────────────────────────────────────┐  │
│  SEPARATION          │  │                                    │  │
│                      │  │  Animated graduated cylinder:       │  │
│  Water Separated:    │  │                                    │  │
│  ┌──────────────┐    │  │  140 mL emulsion                   │  │
│  │   77.0       │    │  │  ├── Oil phase (top): amber        │  │
│  │   %          │    │  │  ├── Emulsion zone (middle): mixed │  │
│  └──────────────┘    │  │  └── Water phase (bottom): blue    │  │
│                      │  │                                    │  │
│  Volume Separated:   │  │  The water level rises from 0%     │  │
│     30.8 mL          │  │  to predicted separation % over    │  │
│  Volume Retained:    │  │  a 3-second animation when user    │  │
│      9.2 mL          │  │  clicks "Run Separation."          │  │
│                      │  │                                    │  │
│  Estimated BS&W:     │  │  Graduation marks on the cylinder  │  │
│  ┌──────────────┐    │  │  show mL and % scales.             │  │
│  │    6.6       │    │  │                                    │  │
│  │    %         │    │  └────────────────────────────────────┘  │
│  └──────────────┘    │                                          │
│  (= water retained   │  Model: XGBoost                          │
│   as % of total      │  R² (LOOCV): 96.55%                     │
│   emulsion)          │  Confidence: ± 4.7% (RMSE)              │
│                      │                                          │
│  Confidence:         │  NOTE: Predictions validated against     │
│  ██████████░░  HIGH  │  centrifuge data from CSC DuNoüy         │
│  (within training    │  Tensiometer study. Samples A, C, D, E.  │
│   data range)        │  Generalization to other crudes requires │
│                      │  additional validation data.             │
│  [ RUN SEPARATION ]  │                                          │
│                      │                                          │
└──────────────────────┴──────────────────────────────────────────┘
```

### BS&W Calculation

The BS&W estimate displayed is calculated as:

```
BS&W (%) = (Water_in_emulsion - Water_separated) / Emulsion_volume × 100

Where:
  Water_in_emulsion (mL) = Emulsion_volume × (water_pct / 100)
  Water_separated (mL) = Water_in_emulsion × (predicted_separation_pct / 100)
  BS&W = remaining water as % of total volume
```

Example for the current display:
```
  Emulsion volume: 140 mL
  Water content: 28.57% → Water in emulsion: 40.0 mL
  Predicted separation: 77.0% → Water separated: 30.8 mL
  Water retained: 40.0 - 30.8 = 9.2 mL
  BS&W = 9.2 / 140 × 100 = 6.6%
```

### Graduated Cylinder Animation

The cylinder is rendered as a 2D cross-section (not 3D — clarity over visual complexity):
- Total height represents emulsion volume (140 mL)
- Graduation marks every 10 mL on the left side
- Percentage scale on the right side
- Three phases shown as colored regions with clear boundaries:
  - Top: oil phase (amber, colored by API)
  - Middle: unresolved emulsion zone (gradient between oil and water colors)
  - Bottom: separated water (blue)

When user clicks "Run Separation":
1. Cylinder starts fully mixed (uniform emulsion color)
2. Over 3 seconds, water phase descends and collects at bottom
3. Oil phase clarifies at top
4. Emulsion zone shrinks in the middle
5. Final state shows the three distinct phases with the water level at the predicted separation percentage

The animation rate is proportional to the ESI: low ESI → fast separation (1.5 sec), high ESI → slow separation (4 sec). This physically communicates emulsion stability through the animation itself.

---

## Screen 5: SCENARIO COMPARISON (Optional Advanced View)

**Purpose:** Compare two different crude oils or two different operating conditions side by side. This is the decision-support view for production engineers evaluating treatment options.

### Layout

Split screen. Left and right panels each contain a compact version of Screens 2-4 (IFT surface, emulsion state, separation forecast). User configures each panel independently.

Use case examples:
- "What happens if I increase temperature from 40°C to 80°C for this crude?"
- "How does Sample A compare to Sample E at the same conditions?"
- "At what brine concentration does this crude become difficult to separate?"

Each panel has its own input controls and its own prediction outputs. A summary bar at the bottom shows the delta between the two scenarios:

```
  ΔT = +40°C → ΔIFT = -1.8 dynes/cm → ΔBS&W = -3.2% → RECOMMENDATION: Increase temperature
```

---

## Data Flow Architecture

```
User Input (Screen 1)
    │
    ▼
Input Validation Layer
    │  - Check physical ranges
    │  - Detect interpolation vs extrapolation
    │  - Calculate distance to training data
    │
    ▼
ML Prediction Engine
    │  - SVR model: IFT prediction (primary)
    │  - Gradient Boosting model: IFT prediction (secondary, for SHAP)
    │  - XGBoost model: Centrifuge separation prediction
    │  - SHAP explainer: Feature contributions for current input
    │
    ▼
Derived Calculations
    │  - Emulsion Stability Index (ESI)
    │  - Film drainage time estimate
    │  - Droplet size distribution parameters
    │  - BS&W estimate from separation prediction
    │
    ▼
Visualization Rendering
    │  - 3D IFT response surface (Plotly/Three.js)
    │  - Emulsion schematic (Canvas/SVG)
    │  - Graduated cylinder animation (Canvas/SVG)
    │  - SHAP waterfall chart
    │  - Performance curves
    │
    ▼
Confidence Reporting
    - RMSE-based prediction interval
    - Interpolation/extrapolation flag
    - Per-sample validation metrics
    - Model version and training data timestamp
```

---

## Confidence and Uncertainty Reporting

Every prediction in PETRA must include uncertainty information. This is what separates a laboratory instrument from a toy.

### Prediction Interval

For each IFT prediction, report: **predicted value ± RMSE**

The RMSE from LOOCV for each model:
- SVR: ± 0.395 dynes/cm
- CatBoost: ± 0.513 dynes/cm
- Gradient Boosting: ± 0.554 dynes/cm

For centrifuge separation: ± 4.7% (XGBoost RMSE)

### Confidence Level Indicator

Based on the distance of the user's input from the training data:

- **HIGH** (green): Input is within the convex hull of training data
- **MODERATE** (amber): Input is near the boundary of training data (within 1.5× the max inter-sample distance)
- **LOW** (red): Input is outside training data range. Display explicit warning: "Prediction is an extrapolation. Physical measurement recommended."

### Model Transparency

Always visible in a footer or info panel:
```
Model: SVR (RBF kernel, C=100, γ=scale, ε=0.1)
Training data: 100 IFT measurements, 4 Niger Delta crude oil samples
Validation: LOOCV R² = 99.60%, RMSE = 0.395 dynes/cm
LOSO R²: Not validated for unseen crude types (n=4 insufficient)
Last updated: [date]
```

This is not optional. Any lab instrument has a calibration certificate. This is the computational equivalent.

---

## Limitations Statement (displayed in application)

The following text must be accessible from every screen via an info icon:

"PETRA predictions are based on machine learning models trained on interfacial tension measurements from four Niger Delta crude oil samples (API range: 15-39°, pH range: 5.2-7.6) using a CSC DuNoüy Tensiometer (Model 70535) at atmospheric pressure. Brine concentrations in the training data range from 0.02 to 0.10 ppm NaCl equivalent.

Predictions are most reliable for crude oils with properties within the training data range. For crude oils outside this range, or at conditions not covered by the training data (pressures above atmospheric, brine concentrations above 0.10 ppm, temperatures above 80°C), physical measurement is recommended.

The models have been validated using Leave-One-Out Cross-Validation (within-sample) but not Leave-One-Sample-Out validation (cross-sample generalization requires additional diverse crude oil samples). Expanding the training dataset to 10-20 crude oil types is recommended before operational deployment."

---

## File Deliverables

When implemented, the application directory structure should be:

```
petra/
├── app.py                    # Main application entry point
├── models/
│   ├── svr_ift.pkl          # Trained SVR model for IFT
│   ├── gb_ift.pkl           # Trained Gradient Boosting for IFT + SHAP
│   ├── xgb_centrifuge.pkl   # Trained XGBoost for centrifuge separation
│   ├── scaler_ift.pkl       # StandardScaler fitted on IFT training data
│   └── scaler_cent.pkl      # StandardScaler for centrifuge data
├── data/
│   ├── training_samples.csv  # The 4 training sample properties
│   └── training_bounds.json  # Min/max for each feature (for validation)
├── physics/
│   ├── emulsion_model.py    # Droplet size, film drainage calculations
│   ├── separation_model.py  # Stokes' law, hindered settling
│   └── constraints.py       # Physical range validation
├── static/
│   └── style.css            # Dark theme, typography, layout
└── requirements.txt
```
