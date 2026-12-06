# Meanline Single Stage Analysis

# Author: Rugved Dikay
# Date: 11/24/2026

# Description: For a given blade speed, this script analyzes the velocity triangles of a single stage turbine design 
#              and produces an output CSV file with relevant information

### Imports

import numpy as np
from single_stage import single_stage_turbine, DEFAULT_GEOM_STATOR, DEFAULT_GEOM_ROTOR, DEFAULT_LOSSES, AN2_MAX_DEFAULT
import matplotlib.pyplot as plt
from design_point_picker import DesignPointPicker, export_design_csv

### Chosen Design Point & Boundary Conditions

# Boundaries
mdot_core = 30 # Core engine mdot, kg/s
mdot_cool_s = 1.819 # Cooling mdot for stator, kg/s
mdot_cool_r = 1.355 # Cooling mdot for rotor, kg/s
P01 = 20*(10**5) # Inlet stag. pressure, Pa
T01 = 1850 # Inlet stag. temperature, K
r_mean = 0.30 # Arbritaraily chosen value (will change this to approach more reasonable design)
PR = 4.1                                        # P01/P3 (held fixed)
AN2_LIMIT = 3.2e7                               # structural limit on A*N^2 [m^2 rpm^2], applied at stations 1, 2 and 3
M_inlet = 0.25 # Inlet mach number (arbritrary)
T3_min = T01 / (PR**(0.3/1.3)) # Minimum possible exit temperature (isentropic expansion to P3 = P01/PR)

# Target Speed
U_target = 490 # Target blade rotational speed, m/s

### Computations

# Sweep ranges
reac_vec = np.linspace(0.1, 0.9, 21) # Range of reaction values to sweep over
phi_vec = np.linspace(0.2, 0.8, 21) # Range of stator flow coefficient values to sweep over

# Generate all design point combinations
Reac, Phi = np.meshgrid(reac_vec, phi_vec)

# Number of design points
n_points = Reac.size

# Store numerical outputs (exclude final sol dictionary)
output_names = [
    "T03", "P03", "eta_tt", "eta_ts", "W",
    "A1", "A2", "A3", "h1", "h2", "h3",
    "Y_s", "Y_r", "alpha2", "beta2", "beta3",
    "M2", "M2R", "M3", "M3R",
    "P2", "T2", "T3", "P02", "T02", "alpha3",
    "N_rpm",
    "r_hub1", "r_tip1",
    "r_hub2", "r_tip2",
    "r_hub3", "r_tip3",
    "AN2_1", "AN2_2", "AN2_3", "sc_op_s", "sc_opt_r", "psi", "lambda_s","lambda_r"
]

# Preallocate storage
results = np.full((n_points, len(output_names)), np.nan)

# Store full solution dictionaries separately
solutions = []

# Store corresponding design inputs
design_points = np.column_stack((Reac.ravel(), Phi.ravel()))

# Run sweep for all design points
for k, (reac, phi) in enumerate(design_points):

    output = single_stage_turbine(
        T01, P01, P01/PR,
        mdot_core, mdot_cool_s, mdot_cool_r,
        reac, r_mean, U_target,
        geom_s=DEFAULT_GEOM_STATOR,
        geom_r=DEFAULT_GEOM_ROTOR,
        loss_select=DEFAULT_LOSSES,
        phi=phi,
        debug=False,
        AN2_max=AN2_LIMIT
    ) # Output vector from single_stage_turbine function, includes final sol dictionary as last element

    # Store numerical outputs (exclude final sol dictionary)
    results[k, :] = output[:-1]

    # Store full solution dictionary
    solutions.append(output[-1])

# Convert results into a dictionary for easier access
results_dict = {
    name: results[:, i]
    for i, name in enumerate(output_names)
}

# Add design inputs
results_dict["reaction"] = design_points[:, 0]
results_dict["phi"] = design_points[:, 1]

print(f"Completed {n_points} design points.")
print(f"Valid designs: {np.sum(np.isfinite(results[:, 0]))}")
print(f"Invalid designs: {np.sum(~np.isfinite(results[:, 0]))}")

# Efficiency Contour Plots

eta_tt = results_dict["eta_tt"]
eta_ts = results_dict["eta_ts"]

# Reshape results back into the meshgrid dimensions
ETA_TT = eta_tt.reshape(Reac.shape)
ETA_TS = eta_ts.reshape(Reac.shape)

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Total-to-total efficiency
c1 = ax[0].contourf(
    Reac, Phi, ETA_TT,
    levels=20,
    cmap="viridis"
)
fig.colorbar(c1, ax=ax[0], label="Total-to-Total Efficiency")

ax[0].set_title("Total-to-Total Efficiency")
ax[0].set_xlabel("Degree of Reaction")
ax[0].set_ylabel("Flow Coefficient ($V_x/U$)")

# Total-to-static efficiency
c2 = ax[1].contourf(
    Reac, Phi, ETA_TS,
    levels=20,
    cmap="viridis"
)
fig.colorbar(c2, ax=ax[1], label="Total-to-Static Efficiency")

ax[1].set_title("Total-to-Static Efficiency")
ax[1].set_xlabel("Degree of Reaction")
ax[1].set_ylabel("Flow Coefficient ($V_x/U$)")

plt.tight_layout()
plt.show()

valid = np.isfinite(results_dict["eta_tt"]).reshape(Reac.shape)

fig, ax = plt.subplots(figsize=(7, 5))

c = ax.contourf(
    Reac, Phi, valid.astype(int),
    levels=[-0.5, 0.5, 1.5],
    colors=["lightcoral", "lightgreen"]
)

ax.set_title("Feasible Design Space")
ax.set_xlabel("Degree of Reaction")
ax.set_ylabel("Flow Coefficient ($V_x/U$)")

plt.tight_layout()
plt.show()

import csv
from CoolProp.CoolProp import PropsSI

# Finding Optimal Point and Exporting to CSV

valid = np.isfinite(results_dict["eta_tt"]) # Select only valid designs

if not np.any(valid):
    raise ValueError("No feasible turbine designs found.")

# Select the design point with the highest total-to-static efficiency (or any other metric you prefer)
valid_indices = np.where(valid)[0]
best_idx = valid_indices[np.argmax(results_dict["eta_ts"][valid])] # Comment this out if picking target point

# Uncomment the following lines to select a design point closest to a target point in the design space
# target_point = np.array([0.54, 0.74])
# distances = np.linalg.norm(design_points[valid] - target_point, axis=1)
# best_idx = valid_indices[np.argmin(distances)]

# ---------------------------------------------------------
# Contour plots: Zweifel loading, stage loading and blade count
# ---------------------------------------------------------

# Limits drawn as dashed black contour lines on the maps (edit as needed)
ZWEIFEL_LIMITS = (0.75, 1.25)   # acceptable Zweifel window, both rows
PSI_LIMIT = 2.2                 # maximum stage loading, psi = dh0 / U^2
BLADE_LIMIT = 80                # maximum blade count, both rows

# Blade counts for every design point, computed the same way as the CSV export further down:
# chord = h / (h/c), pitch = chord * (s/c), N = ceil(2*pi*r_mean / pitch)
chord_s_all = results_dict["h2"] / DEFAULT_GEOM_STATOR["h_over_c"]   # stator chord from exit height
chord_r_all = results_dict["h3"] / DEFAULT_GEOM_ROTOR["h_over_c"]    # rotor chord from exit height
blades_s_all = np.ceil(2 * np.pi * r_mean / (chord_s_all * results_dict["sc_op_s"]))
blades_r_all = np.ceil(2 * np.pi * r_mean / (chord_r_all * results_dict["sc_opt_r"]))

best_reac, best_phi = design_points[best_idx]   # selected design, marked with a star on every map


def contour_panel(ax, values, title, label, limits=(), cmap="viridis"):
    """Filled contour of one quantity over reaction and flow coefficient (infeasible points are blank)."""
    Z = values.reshape(Reac.shape)
    c = ax.contourf(Reac, Phi, Z, levels=20, cmap=cmap)
    fig.colorbar(c, ax=ax, label=label)

    # Dashed lines at the limits (only those that fall inside the plotted data range)
    lines = [v for v in limits if np.nanmin(Z) < v < np.nanmax(Z)]
    if lines:
        cs = ax.contour(Reac, Phi, Z, levels=lines, colors="k", linestyles="--", linewidths=1.3)
        ax.clabel(cs, fmt="%g", fontsize=9)

    ax.plot(best_reac, best_phi, "w*", mec="k", ms=14)
    ax.set_title(title)
    ax.set_xlabel("Degree of Reaction")
    ax.set_ylabel("Flow Coefficient ($V_x/U$)")


fig, axes = plt.subplots(2, 3, figsize=(18, 9))

contour_panel(axes[0, 0], results_dict["lambda_s"], "Stator Zweifel Loading", "Zweifel coefficient",
              limits=ZWEIFEL_LIMITS)
contour_panel(axes[0, 1], results_dict["lambda_r"], "Rotor Zweifel Loading", "Zweifel coefficient",
              limits=ZWEIFEL_LIMITS)
contour_panel(axes[0, 2], results_dict["psi"], "Stage Loading", r"$\psi = \Delta h_0 / U^2$",
              limits=(PSI_LIMIT,), cmap="plasma")
contour_panel(axes[1, 0], blades_s_all, "Stator Blade Count", "Number of blades",
              limits=(BLADE_LIMIT,), cmap="cividis")
contour_panel(axes[1, 1], blades_r_all, "Rotor Blade Count", "Number of blades",
              limits=(BLADE_LIMIT,), cmap="cividis")

# Last panel: where every limit above is met at the same time
meets_all = (
    (results_dict["lambda_s"] >= ZWEIFEL_LIMITS[0]) & (results_dict["lambda_s"] <= ZWEIFEL_LIMITS[1]) &
    (results_dict["lambda_r"] >= ZWEIFEL_LIMITS[0]) & (results_dict["lambda_r"] <= ZWEIFEL_LIMITS[1]) &
    (results_dict["psi"] <= PSI_LIMIT) &
    (blades_s_all <= BLADE_LIMIT) & (blades_r_all <= BLADE_LIMIT)
)   # NaN (infeasible) points compare False, so they are excluded automatically
axes[1, 2].contourf(Reac, Phi, meets_all.reshape(Reac.shape).astype(int),
                    levels=[-0.5, 0.5, 1.5], colors=["lightcoral", "lightgreen"])
axes[1, 2].plot(best_reac, best_phi, "k*", ms=14)
axes[1, 2].set_title("Meets Zweifel, Stage Loading and Blade Count Limits")
axes[1, 2].set_xlabel("Degree of Reaction")
axes[1, 2].set_ylabel("Flow Coefficient ($V_x/U$)")

print(f"Points meeting all limits: {int(meets_all.sum())} of {n_points}")

# Inputs the point picker needs to re-run and export any design you click on
design_cfg = dict(
    T01=T01, P01=P01, PR=PR,
    mdot_core=mdot_core, mdot_cool_s=mdot_cool_s, mdot_cool_r=mdot_cool_r,
    r_mean=r_mean, U_target=U_target, AN2_limit=AN2_LIMIT,
    geom_s=DEFAULT_GEOM_STATOR, geom_r=DEFAULT_GEOM_ROTOR, loss_select=DEFAULT_LOSSES,
    output_names=output_names,
)

# Optional: (reaction, phi) points to export and draw as soon as the figure opens (exact values, not grid-snapped).
# You can also click any panel, or type points into the box under the figure at any time.
POINTS_OF_INTEREST = []          # e.g. [(0.45, 0.50), (0.60, 0.40)]

# Click any panel: exports that design's CSV to "single stage design points" and opens its blades
picker = DesignPointPicker(fig, list(axes.ravel()), Reac, Phi, np.isfinite(results_dict["eta_tt"]), design_cfg,
                           points=POINTS_OF_INTEREST)

plt.tight_layout(rect=(0, 0.05, 1, 0.97))   # leave room for the point entry box
plt.show()   # close the figure windows to continue to the best-design export below

# Recover the selected design and export its CSV (same function the point picker uses)
filename = "best_single_stage_turbine_design.csv"
design = export_design_csv(design_points[best_idx, 0], design_points[best_idx, 1], design_cfg, filename, debug=True)

best = design["best"]
reaction = design["reaction"]
phi = design["phi"]

print(f"\nBest design exported to: {filename}")
print(f"Reaction: {reaction:.4f}")
print(f"Flow coefficient: {phi:.4f}")
print(f"Total-to-static efficiency: {best['eta_ts']:.4f}")
print(f"Total-to-total efficiency: {best['eta_tt']:.4f}")