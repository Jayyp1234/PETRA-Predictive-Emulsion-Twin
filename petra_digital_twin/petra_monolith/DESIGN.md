# Design System Strategy: The Synthetic Observer

## 1. Overview & Creative North Star
The Creative North Star for this design system is **"The Synthetic Observer."** 

In high-stakes laboratory environments, clarity is not just an aesthetic choice—it is a safety and performance requirement. This system moves beyond the generic "SaaS dashboard" aesthetic to embrace a **Technical Brutalist** philosophy. It is designed to feel like a high-precision instrument carved from a single monolithic block of silicon and glass. 

We break the "template" look through **Intentional Asymmetry** and **Tonal Depth**. By eschewing the industry-standard rounded corner (Border Radius: 0), we lean into a sharp, uncompromising architectural language. The UI does not apologize for its complexity; instead, it organizes high-density data through a rigorous grid and sophisticated tonal layering, creating an environment that feels authoritative, cold, and hyper-precise.

---

## 2. Colors
This system utilizes a "Dark Field" standard to minimize eye strain in low-light control rooms while allowing ML predictions and physical state indicators to "glow" with intentionality.

### Surface Hierarchy & Nesting
To move beyond flat, uninspired grids, we use a stacking principle of surface tiers. Boundaries are defined by light, not lines.
*   **Base Layer (`surface-container-lowest` / #0A0E17):** The "void" or the desk on which the instruments sit.
*   **Primary Panel (`surface-container-low` / #111827):** The main working area for data modules.
*   **Active Focus (`surface-container-high` / #262A34):** Used for hovered states or active selection zones.

### The "No-Line" Rule
Explicitly prohibit 1px solid borders for general sectioning. Boundaries must be defined through background color shifts. For example, a `surface-container-high` module should sit directly against a `surface-container-low` background. 

### Signature Textures & Gradients
Flat colors are for placeholders; physical states require "Visual Soul."
*   **Crude Oil:** A linear gradient from `#2C1810` to `#8B6914`. Use this to represent volume and density in visualizations.
*   **Phase Interface:** For the emulsion film, use `tertiary_container` at 40% opacity with a subtle 2px vertical jitter to simulate fluid dynamics.
*   **ML Prediction:** Use the Amber (`#F5A623`) with a subtle outer glow (0px 0px 8px) to distinguish "Simulated" data from "Live" sensor data.

---

## 3. Typography
The typography scale is a dialogue between human-readable labels and machine-driven precision.

*   **Editorial Headlines (Space Grotesk):** Used for major section headers (`display-lg` to `headline-sm`). Its geometric quirks provide a high-end, bespoke feel that signals this is a premium tool, not a generic utility.
*   **The Utility Workhorse (Inter):** Used for all labels, body text, and documentation (`body-md`, `label-sm`). Inter provides the neutral, legible foundation required for dense information architecture.
*   **The Data Engine (JetBrains Mono):** **Non-negotiable** for all numerical readings, panel titles, and ML confidence scores. Monospace characters ensure that values do not "jitter" or shift the layout as numbers fluctuate in real-time.

---

## 4. Elevation & Depth
In a system with `border-radius: 0`, traditional drop shadows feel cluttered and "cheap." We achieve depth through **Tonal Layering** and **Atmospheric Refraction**.

*   **The Layering Principle:** Stacking must be logical. A nested container must always be a higher tier (brighter) than its parent to "lift" toward the user.
*   **Glassmorphism & Depth:** For floating modals or "Instrument Overlays," use a semi-transparent `surface_container` with a `backdrop-blur` of 12px. This creates a "frosted lens" effect that maintains context of the data underneath while focusing the user's attention.
*   **The "Ghost Border" Fallback:** Where separation is absolutely critical for accessibility, use a "Ghost Border." This is a 1px stroke using `outline_variant` at 15% opacity. Never use 100% opaque borders for non-interactive elements.

---

## 5. Components

### Instrument-Style Inputs
Inputs should not look like "web forms." They should look like physical modules.
*   **Text Inputs:** Use `surface_container_lowest` for the field background with a `0px` radius. The label sits in `label-sm` (Inter) above the field. On focus, use a 1px `secondary` solid bottom border only—no full box focus.
*   **Buttons:**
    *   **Primary:** Solid `primary_container`. High-contrast `on_primary_container` text.
    *   **Secondary:** Ghost variant. No background, 1px `outline` border at 30% opacity.
    *   **Action State:** On hover, the button background should "illuminate" with a 10% opacity increase.

### Data Visualization & Gauges
*   **Readings:** Always use JetBrains Mono. Predictive values (`#F5A623`) should be styled with a slightly heavier weight than historical reference data (`#00B4D8`).
*   **Micro-Sparklines:** Use 1px paths without area fills to maintain high information density without visual "noise."
*   **Alerts:** For Critical states (`#EF4444`), use a pulsing background tint (5% opacity) across the entire panel rather than a small icon.

### Lists & Tables
*   **Rule of Silence:** No horizontal dividers. Use 8px or 12px vertical spacing to define rows. 
*   **Zebra Striping:** Use `surface_container_low` and `surface_container_lowest` for alternating rows to maintain the "No-Line" rule.

---

## 6. Do's and Don'ts

### Do
*   **DO** use strict 8px grid alignments for all module placements.
*   **DO** allow data to breathe through generous "negative space" between primary panels, even while the content inside those panels is dense.
*   **DO** use monochromatic icons (2px stroke weight) to keep the focus on color-coded data values.

### Don't
*   **DON'T** use rounded corners. A single 4px radius will break the architectural integrity of the entire system.
*   **DON'T** use standard "Drop Shadows." If a layer needs to feel elevated, use a background color shift or a wide, 4% opacity ambient glow.
*   **DON'T** use Inter for numerical data. It lacks the tabular properties required for laboratory-grade precision.