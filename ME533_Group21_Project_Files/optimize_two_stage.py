"""
Finds the design with the best total-to-total efficiency for the conventional two-stage turbine,
by searching over stage-1 reaction R1 and flow coefficient phi (phi1 = phi2 = phi), and reports the
total-to-static efficiency, reaction, power and flow coefficient at that design.
Everything else is held at the baseline below.

Step 1: coarse grid over R1 and phi.
Step 2: finer grid around the best coarse point.

Run:  python optimize_two_stage.py   (needs meanline_two_stage.py and KO_losses.py in the same folder)
"""
import numpy as np
import matplotlib.pyplot as plt
from meanline_two_stage import meanline_two_stage

MAKE_PLOTS = True

# Baseline inputs
T01 = 1850.0  # [K]
P01 = 20e5  # [Pa]
mdot = 30.0  # [kg/s]
PR_ts = 4.1
fluid = 'Air'
alpha_in = 0.0  # [deg]
AN2_max = 3.2e7  # [m^2 rpm^2]

x1 = 0.5  # stage-1 work fraction
alpha_exit = 0.0  # [deg]
U = 500.0  # [m/s]
N_rpm = None  # sized from AN2_max

h_over_c = 1.5
tmax_over_c = 0.20
bx_over_c = 0.80
k_over_h = 0.01
shrouded = False
zweifel = 0.8
t_te_over_c = 0.03
loss_select = [1, 2, 3, 4]
tol = 1e-7
max_iter = 60

# Search ranges
R1_coarse = np.arange(0.0, 0.80001, 0.05)
phi_coarse = np.arange(0.25, 1.00001, 0.05)
fine_half_width = 0.05  # fine grid covers best coarse point +/- this
fine_step = 0.005


def evaluate(R1, phi):
    """Run one design. Returns eta_tt, eta_ts, power [W], R2, res (NaN if no solution or not allowed)."""
    out = meanline_two_stage(phi1=phi, phi2=phi, x1=x1, R1=R1, alpha_exit=alpha_exit, U=U, N_rpm=N_rpm,
                             T01=T01, P01=P01, mdot=mdot, PR_ts=PR_ts, fluid=fluid,
                             alpha_in=alpha_in, AN2_max=AN2_max, h_over_c=h_over_c,
                             tmax_over_c=tmax_over_c, bx_over_c=bx_over_c, k_over_h=k_over_h,
                             shrouded=shrouded, zweifel=zweifel, t_te_over_c=t_te_over_c, loss_select=loss_select, tol=tol, max_iter=max_iter)
    eta_tt = out[2]
    eta_ts = out[3]
    res = out[7]
    if not res['converged']:
        return np.nan, np.nan, np.nan, np.nan, res
    # Reject designs with negative reaction or a row turning more than 120 deg
    if R1 < 0 or res['R2'] < 0:
        return np.nan, np.nan, np.nan, np.nan, res
    for row in res['rows']:
        if row['turning'] > 120:
            return np.nan, np.nan, np.nan, np.nan, res
    return eta_tt, eta_ts, res['power'], res['R2'], res


def grid_search(R1_values, phi_values):
    n_phi = len(phi_values)
    n_R1 = len(R1_values)
    ett = np.full((n_phi, n_R1), np.nan)
    ets = np.full((n_phi, n_R1), np.nan)
    pwr = np.full((n_phi, n_R1), np.nan)
    for i in range(n_phi):
        for j in range(n_R1):
            a, b, c, d, res = evaluate(R1_values[j], phi_values[i])
            ett[i, j] = a
            ets[i, j] = b
            pwr[i, j] = c
    return ett, ets, pwr


def best_point(values, R1_values, phi_values):
    best = -np.inf
    best_R1 = np.nan
    best_phi = np.nan
    for i in range(len(phi_values)):
        for j in range(len(R1_values)):
            v = values[i, j]
            if not np.isnan(v) and v > best:
                best = v
                best_R1 = R1_values[j]
                best_phi = phi_values[i]
    return best, best_R1, best_phi


def fine_range(center, lo_limit, hi_limit):
    lo = max(center - fine_half_width, lo_limit)
    hi = min(center + fine_half_width, hi_limit)
    return np.arange(lo, hi + 1e-9, fine_step)


# Coarse grid search
print(f'Coarse grid: {len(R1_coarse)} x {len(phi_coarse)} designs ...')
ett_c, ets_c, pwr_c = grid_search(R1_coarse, phi_coarse)

# Refine around the best eta_tt from the coarse grid
v, R1_b, phi_b = best_point(ett_c, R1_coarse, phi_coarse)
R1_f = fine_range(R1_b, R1_coarse[0], R1_coarse[-1])
phi_f = fine_range(phi_b, phi_coarse[0], phi_coarse[-1])
print(f'Refining around R1 = {R1_b:.2f}, phi = {phi_b:.2f}: {len(R1_f)} x {len(phi_f)} designs ...')
ett_f, ets_f, pwr_f = grid_search(R1_f, phi_f)
v, R1_b, phi_b = best_point(ett_f, R1_f, phi_f)

# Outputs
ett, ets, pwr, R2, res = evaluate(R1_b, phi_b)
print()
print(f'Fixed: U = {U:.0f} m/s, x1 = {x1}, alpha_exit = {alpha_exit} deg, PR_ts = {PR_ts}, '
      f'T01 = {T01:.0f} K, mdot = {mdot} kg/s, N sized from AN2')
print()
print('Best total-to-total efficiency design')
print(f'  eta_tt          = {ett:.4f}')
print(f'  eta_ts          = {ets:.4f}')
print(f'  power           = {pwr / 1e6:.3f} MW')
print(f'  reaction R1, R2 = {R1_b:.3f}, {R2:.3f}')
print(f'  phi1 = phi2     = {phi_b:.3f}')
print(f'  psi1, psi2      = {res["psi1"]:.3f}, {res["psi2"]:.3f}')
print(f'  N               = {res["N_rpm"]:.0f} rpm')

# Plots
if MAKE_PLOTS:
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    panels = [(ett_c, 'Total-to-total efficiency', 1),
              (ets_c, 'Total-to-static efficiency', 1),
              (pwr_c, 'Power [MW]', 1e-6)]
    for k in range(3):
        data, title, scale = panels[k]
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('lightgrey')
        im = ax[k].pcolormesh(R1_coarse, phi_coarse, np.ma.masked_invalid(data * scale), cmap=cmap, shading='nearest')
        fig.colorbar(im, ax=ax[k])
        ax[k].plot(R1_b, phi_b, 'r*', ms=14)
        ax[k].set_title(title + '  (star = best eta_tt, grey = rejected)', fontsize=10)
        ax[k].set_xlabel('Stage-1 reaction R1')
        ax[k].set_ylabel('Flow coefficient phi1 = phi2')
    fig.suptitle(f'Coarse search (U = {U:.0f} m/s, x1 = {x1}, alpha_exit = {alpha_exit} deg)')
    fig.tight_layout()
    plt.show()