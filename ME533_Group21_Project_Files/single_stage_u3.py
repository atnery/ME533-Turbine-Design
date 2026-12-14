# Single Stage Code w/ U3 iteration loop

# Author(s): Rugved Dikay
# Date: 12/14/2026

# Description:
# This code solves for the flow through a single stage turbine with prescribed boundary conditions.

# Library imports

import traceback
import numpy as np
from CoolProp.CoolProp import PropsSI
from KO_losses import ko_losses
from scipy.optimize import root_scalar

MAX_ITER = 100      # Max iterations for BOTH loops
TOL_P3 = 1e-4       # Relative tolerance on exit static pressure match (outer loop)
TOL_P2 = 1e-6       # Relative tolerance on stator exit pressure (inner loop)
AN2_MAX_DEFAULT = 3.2e7   # Structural limit on A*N^2 at stator inlet, stator exit AND rotor exit [m^2 rpm^2]

# Order of the values returned by single_stage_turbine (last entry is the full results dict)
OUTPUT_NAMES = [
    "T03", "P03", "eta_tt", "eta_ts", "W",
    "A1", "A2", "A3", "h1", "h2", "h3",
    "Y_s", "Y_r", "alpha2", "beta2", "beta3",
    "M2", "M2R", "M3", "M3R",
    "P2", "T2", "T3", "P02", "T02", 
    "T02R", "T03R", "P02R", "P03R", 
    "alpha3",
    "N_rpm", "U_rotor",
    "r_hub1", "r_tip1",
    "r_hub2", "r_tip2",
    "r_hub3", "r_tip3",
    "AN2_1", "AN2_2", "AN2_3", 
    "sc_opt_s", "sc_opt_r", "psi", 
    "lambda_s","lambda_r", "sol"
]

# Blade geometry NOT supplied by the caller is derived from these ratios (preliminary design values)
DEFAULT_GEOM_STATOR = dict(
    h_over_c=0.6,           # blade height / chord
    tmax_over_c=0.18,       # max thickness / chord
    ax_over_c=0.692,         # axial chord / chord
    clearance_over_h=0.01, # rotor tip clearance / blade height
    shrouded=True,         # rotor shroud
    s_over_c=0.80,          # pitch / chord (used by the Aungier profile-loss fits)  <-- placeholder, set yours
    te_over_o=0.088,       # trailing-edge thickness / throat opening (t/o)
)

DEFAULT_GEOM_ROTOR = dict(
    h_over_c=0.7,           # blade height / chord
    tmax_over_c=0.169,       # max thickness / chord
    ax_over_c=0.905,         # axial chord / chord
    clearance_over_h=0.01, # rotor tip clearance / blade height
    shrouded=False,         # rotor shroud
    s_over_c=0.80,          # pitch / chord (used by the Aungier profile-loss fits)  <-- placeholder, set yours
    te_over_o=0.068,         # trailing-edge thickness / throat opening (t/o)
)

DEFAULT_LOSSES = [1, 2, 3, 4] # Consider all losses by default: 1 profile, 2 secondary, 3 tip clearance, 4 trailing edge

def _ko_Y(row, V_in, ang_in, V_out, ang_out, P0_in, P_in, P0_out, P_out,
          T_in, T_out, rho_out, mu_out, height, r_tip, r_hub, gamma, R, geom, dh0, loss_select):
    """
    Wrapper around ko_losses. Angles in degrees; for a rotor pass RELATIVE velocities/angles/pressures.
    Returns the ko_losses tuple (Y_total, Y_profile, Y_secondary, Y_clearance, Y_trailing_edge, Y_shock).
    """
    chord = height / geom['h_over_c'] # Chord length from height and h/c ratio
    V = [V_in, ang_in, P0_in, P_in, V_out, ang_out, P0_out, P_out]
    G = [chord, geom['tmax_over_c'] * chord, r_hub, r_tip,
         geom['ax_over_c'] * chord, height, geom['clearance_over_h'] * height, geom['s_over_c'], geom['te_over_o']]
    F = [np.sqrt(gamma * R * T_in), np.sqrt(gamma * R * T_out), rho_out, mu_out, gamma]
    B = [row, geom['shrouded']]
    return tuple(float(x) for x in ko_losses(V, G, F, B, dh0, loss_select))

def blade_dim_func(h,r_mean):
    # Function to compute row cross sectional area given blade half height
    return (((r_mean + h)**2 - r_mean**2) + (r_mean**2 - (r_mean - h)**2))*np.pi

def sc_opt_func(angle_in, angle_out):
    # Implements the Ainley-Mathieson formula for optimal blade s/c ratio

    # NOTE: BLADE ANGLES HERE ARE DEFINED RELATIVE TO TANGENTIAL DIRECTION
    # FOR ROTORS JUST INPUT BETA 2 and BETA 3
    # FOR STATORS JUST INPUT ALPHA 1 AND ALPHA 2

    # Computes angles as properly defined for the correlation
    beta1 = 90 - abs(angle_in)
    alpha2 = 90 - abs(angle_out)

    sc_0 = 0.427 + alpha2/58 - (alpha2/93)**2
    sc_1 = 0.224 + (1.575 - alpha2/90)*(alpha2/90)
    xi = (90 - beta1)/(90 - alpha2)
    sc_opt = sc_0 + (sc_1 - sc_0)*abs(xi)*xi # Optimum sc_ratio given blade inlet and exit angles
    return sc_opt

def zweifel_func(angle_in, angle_out, s_c):
    # This function computes the zweifel loading coefficient for blades based on inputted parameters
    
    # Computes angles as properly defined for the correlation
    alpha1 = (90 - abs(angle_in))
    alpha2 = (90 - abs(angle_out))

    cot_alphaM = 0.5 * (1/np.tan(np.radians(alpha2)) - 1/np.tan(np.radians(alpha1))) # Blade mean flow angle cotangent
    alphaM = np.arctan(1/cot_alphaM) # Mean flow angle in radians

    zweifel_coeff = 2*(np.sin(np.radians(alpha2))**2) * (1/np.tan(np.radians(alpha1)) + 1/np.tan(np.radians(alpha2))) * (s_c) / np.sin(alphaM)

    return zweifel_coeff

U3_TOL = 1e-6        # Relative tolerance on rotor exit blade speed U3 (U3 loop)
U3_MAX_ITER = 50     # Max iterations of the U3 loop

def _evaluate(n_th, T01, P01, P3, reac, U, gamma, R, Cp1, Cp3, T3s, V1, V2x, P1, fld,
              mdot_total_2, mdot_total_3, r_mean, geom_s, geom_r, loss_select, u3_state=None):
    """
    This functions performs the primary thermodynamic analysis of the single stage turbine. It contains the outer
    iteration loop for the rotor exit blade speed U3. The inner loop is contained in _evaluate_core, which contains
    the relevant velocity triangle analysis for a singular stage.

    This function updates U3 based on previously converged solution cases.
    """

    # Initialize U3 based on input data
    U3 = U if (u3_state is None or 'U3' not in u3_state) else u3_state['U3']
    for it in range(U3_MAX_ITER):
        res = _evaluate_core(n_th, T01, P01, P3, reac, U, gamma, R, Cp1, Cp3, T3s, V1, V2x, P1, fld,
                             mdot_total_2, mdot_total_3, r_mean, geom_s, geom_r, loss_select, U3)
        if res is None: # If there is no valid solution
            if u3_state is not None: # Checks if there is prior data on U3 from a previous convergent solution
                u3_state.pop('U3', None) # Eliminates the current guess for U3 if a previously convergent solution was found
            return None # No return in case of an invalid solution
        U3_new = U * res['r_mean3'] / r_mean # Update U3 based on the mean radius at rotor exit
        if abs(U3_new - U3) / U3 < U3_TOL: # Check convergence on U3
            res['U3_iters'] = it + 1 # Increase iteration counter for U3 convergence, kept below 50
            if u3_state is not None: 
                u3_state['U3'] = U3_new # Update U3 state vector
            return res # Return data from simulation for valid data point
        U3 = U3_new
    return None

def _evaluate_core(n_th, T01, P01, P3, reac, U, gamma, R, Cp1, Cp3, T3s, V1, V2x, P1, fld,
                   mdot_total_2, mdot_total_3, r_mean, geom_s, geom_r, loss_select, U3):
    """
    This function performs the primary thermodynamic analysis of the single stage turbine.
    """

    # Initialize thermo and stage properties
    g1 = gamma / (gamma - 1) # Compute g, common exponent for isentropic relations

    V3x = V2x*1.2 # Enforce accelerated flow across rotor so increase in velocity by 20%
    W2x = V2x # By velocity triangle definition (ideal)
    T02 = T01 - 50 # Stator exit total temperature with assumed drop due to cooling flows (K)

    # Actual work from assumed total-static efficiency (n_th relative to isentropic drop T01 -> T3s)

    # Computes exit total temperature based on assumed total-static efficiecy during iteration
    T03 = T01 - n_th * (T01 - T3s) #

    h02 = PropsSI('H', 'T', T02, 'P', P3, fld) # Finds total enthalpy at stator exit, ideal gas
    h03 = PropsSI('H', 'T', T03, 'P', P3, fld) # Finds total enthalpy at rotor exit, ideal gas
    W = h02 - h03  # Actual work done by the rotor (J/kg)
    if W <= 0:
        return None

    T3 = T3s # Initial guess for rotor exit static temperature (K)
    gamma3 = Cp3 / (Cp3 - R) # Initialise so g3 is defined even if the loop breaks on iteration 1
    g3 = gamma3 / (gamma3 - 1)
    for i in range(MAX_ITER): # Outer loop to converge T3 based on Euler work and reaction

        h3 = PropsSI('H', 'T', T3, 'P', P3, fld) # Rotor exit static enthalpy
        h2 = h3 + reac * W # Stator exit static enthalpy from reaction, static definition
        T2 = PropsSI('T', 'H', h2, 'P', P3, fld) # Stator exit static temperature

        if T2 >= T02: # Check if static less than total temperature
            return None

        # Stator kinematics
        V2 = (2 * (h02 - h2)) ** 0.5 # Total velocity at stator exit, from h02 - hs2

        # Considers enforced flow coefficient and verified computed velocity is larger in magnitude (vertical component exists)
        if V2 <= V2x:
            return None
        V2t = (V2**2 - V2x**2) ** 0.5 # Tangential velocity at stator exit
        alpha2 = np.degrees(np.arctan(V2t / V2x)) # Stator exit flow angle
        W2t = V2t - U # Relative tangential velocity at stator exit
        W2 = (W2t**2 + W2x**2) ** 0.5 # Relative velocity at stator exit
        beta2 = np.degrees(np.arctan(W2t / W2x)) # Relative flow angle at stator exit

        # Rotor exit kinematics from Euler work equation: W = U*V2t - U3*V3t
        V3t = (U * V2t - W) / U3 # Tangential velocity at rotor exit
        V3 = (V3x**2 + V3t**2) ** 0.5  # Total velocity at rotor exit
        W3t = V3t - U3 # Relative tangential velocity at rotor exit
        W3 = (W3t**2 + V3x**2) ** 0.5  # Relative velocity at rotor exit
        beta3 = np.degrees(np.arctan(W3t / V3x)) # Relative flow angle at rotor exit
        alpha3 = np.degrees(np.arctan(V3t / V3x)) # Absolute flow angle at rotor exit
        T3_new = PropsSI('T', 'H', h03 - V3**2 / 2, 'P', P3, fld) # Rotor exit static T from h3 = h03 - V3^2/2
        if abs(T3_new - T3)/T3 < 1e-6: # Convergence check for T3
            T3 = T3_new
            break
        T3 = T3_new

        Cp3 = PropsSI('C', 'T', T3, 'P', P3, fld) # Update rotor exit specific heat
        gamma3 = (Cp3 / (Cp3 - R)) # Update rotor exit gamma
        g3 = gamma3 / (gamma3 - 1) # Update rotor exit g
    else:
        return None
    
    h3 = PropsSI('H', 'T', T3, 'P', P3, fld) # Update enthalpies and T2 based on the converged T3
    h2 = h3 + reac * W
    T2 = PropsSI('T', 'H', h2, 'P', P3, fld)

    sc_opt_1 = 1.15*sc_opt_func(0,alpha2) # Optimum stator blade pitch / chord ratio (modifying coefficient to control blade size)
    geom_s["s_over_c"] = sc_opt_1
    lambda_s = zweifel_func(0,alpha2,sc_opt_1) # Zweifel loading coefficient for stator

    sc_opt_2 = sc_opt_func(beta2,beta3) # Optimum rotor blade pitch / chord ratio, Slight decrease of optimum value to control blade count and Zweifel
    geom_r["s_over_c"] = sc_opt_2
    lambda_r = zweifel_func(beta2,beta3,sc_opt_2) # Zweifel loading coefficient for rotor

    # Convergence loop for static pressure, stator exit
    P2 = (P1 + P3)/2  # initial guess # Mid point pressure
    converged = False
    for i in range(MAX_ITER): # Inner loop to converge P2 based on KO stator losses
        rho2 = PropsSI('D', 'T', T2, 'P', P2, fld) # Density at stator exit
        mu2 = PropsSI('V', 'T', T2, 'P', P2, fld) # Viscosity at stator exit
        A2 = mdot_total_2 / (rho2 * V2x) # Annular flow area at stator exit

        # Stator blade sizing
        residual2 = lambda x: blade_dim_func(x,r_mean) - A2 # Compute channel height assuming mean-line radius
        sol = root_scalar(residual2,bracket=(0,0.20),method='brentq') # Solves for half height of blade given A2
        h2 = 2*sol.root # Height of stator blades, m

        # Stator hub and tip radii assuming meanline radius, m
        r_tip2 = r_mean + h2/2
        r_hub2 = r_mean - h2/2

        T1 = T01 - V1**2 / (2 * Cp1) # Static temperature at stator inlet, K

        # Updated stator exit thermodynamic properties based on guessed P2
        Cp2 = PropsSI('C', 'T', T2, 'P', P2, fld) # Specific heat at stator exit
        gamma2 = (Cp2 / (Cp2 - R)) # Stator exit gamma
        g2 = gamma2 / (gamma2 - 1) # Stator exit g

        P02_guess = P2 * (T02 / T2) ** g2 # Stagnation pressure at stator exit (guess)
        Y_s_all = _ko_Y('stator', V1, 0.0, V2, alpha2, P01, P1, P02_guess, P2,
                        T1, T2, rho2, mu2, h2, r_tip2, r_hub2,
                        gamma, R, geom_s, 0.0, loss_select) #  KO stator loss coefficient
        Y_s = Y_s_all[0]
        P02 = (P01 + Y_s * P2) / (1 + Y_s) # from Y = (P01-P02)/(P02-P2)
        P2_new = P02 / ((T02 / T2) ** g2)  # static P2 consistent with actual V2
        if abs(P2_new - P2) / P2 < TOL_P2: # Check convergence of pressure
            P2 = P2_new
            converged = True
            break
        P2 = P2_new # Update pressure for loop-re run
    if not converged:
        return None # Return nothing in case of invalid solution

    # Rotor: relative total conditions and KO rotor losses (relative frame)
    T02R = PropsSI('T', 'H', h2 + W2**2 / 2, 'P', P3, fld)   # Relative total T at stator exit
    P02R = P2 * (T02R / T2) ** g2
    T03R = PropsSI('T', 'H', h3 + W3**2 / 2, 'P', P3, fld)   # Relative total T at rotor exit

    P03R_guess = P3 * (T03R / T3) ** g3 # Guess stagnation pressure at rotor exit (relative frame, isentropic definition)

    # Flow properties at exit
    rho3 = PropsSI('D', 'T', T3, 'P', P3, fld)
    mu3 = PropsSI('V', 'T', T3, 'P', P3, fld)

    A3 = mdot_total_3/ (rho3 * V3x)

    if A3 >= np.pi * r_tip2**2: # Hub radius would be imaginary
        return None # Check valid solution for rotor area
    r_tip3 = r_tip2 # Flat tip from stator - rotor blade (only hub contour changes)
    r_hub3 = ((np.pi*r_tip3**2 - A3)/(np.pi))**0.5 # Radius of hub at rotor exit, m
    h3 = r_tip3 - r_hub3 # Height of rotor blades, m

    # KO angle convention: inlet CCW+, exit CW+ -> rotor exit relative angle enters with flipped sign
    Y_r_all = _ko_Y('rotor', W2, beta2, W3, -beta3, P02R, P2, P03R_guess, P3,
                    T2, T3, rho3, mu3, h3, r_tip3, r_hub3, gamma, R, geom_r, W, loss_select) 
    Y_r = Y_r_all[0]
    P03R = (P02R + Y_r * P3) / (1 + Y_r) # Solve for exit total pressure given losses
    P3_calc = P03R / (T03R / T3) ** g3  # exit static pressure implied by losses

    # Mach numbers (absolute and relative) at stator exit (station 2) and rotor exit (station 3)
    a2 = PropsSI('A', 'T', T2, 'P', P2, 'Air')   # speed of sound at station 2
    a3 = PropsSI('A', 'T', T3, 'P', P3, 'Air') # speed of sound at station 3
    M2, M2R = V2 / a2, W2 / a2     # stator exit: absolute, relative
    M3, M3R = V3 / a3, W3 / a3     # rotor exit: absolute, relative

    # Shaft speed, rotor exit mean radius and the speed it implies (the U3 loop drives U3_implied -> U3)
    N_rpm = 60.0 * U / (2 * np.pi * r_mean)  # single shaft speed [rpm]
    r_mean3 = 0.5 * (r_hub3 + r_tip3)
    W_euler = U * V2t - U3 * V3t # Thermodynamic check

    # Stage loading
    psi = W/(U3**2)

    # Outputs return dictionary
    return dict(T03=T03, W=W, T2=T2, T3=T3, P2=P2, P02=P02, P3_calc=P3_calc,
                A2=A2, A3=A3, h2=h2, h3=h3, Y_s=Y_s, Y_r=Y_r,
                alpha2=alpha2, beta2=beta2, beta3=beta3,
                M2=M2, M2R=M2R, M3=M3, M3R=M3R, T02=T02, alpha3=alpha3,
                P02R=P02R, T02R=T02R, P03R=P03R, T03R=T03R, Y_s_all=Y_s_all, Y_r_all=Y_r_all,sc_opt_s=sc_opt_1,sc_opt_r=sc_opt_2,psi=psi,
                lambda_s=lambda_s,lambda_r=lambda_r,U_rotor=U3,r_mean3=r_mean3,W_euler=W_euler,r_hub2=r_hub2,r_tip2=r_tip2,r_hub3=r_hub3,r_tip3=r_tip3,N_rpm=N_rpm)

# Function to calculate the exit flow conditions of a single-stage turbine using the Kacker-Okapuu loss model

def single_stage_turbine(T01, P01, P3, mdot_core, mdot_cool_s, mdot_cool_r, reac, r_mean, U,
                         geom_s=None, geom_r=None,loss_select=None, phi=None, M_inlet = 0.35, debug=False, AN2_max=AN2_MAX_DEFAULT):
    """
    Calculate the exit flow conditions of a single-stage turbine using the Kacker-Okapuu loss model.

    1st loop: Convergence for U3 (50 iterations)
        2nd loop: Convergence on stage total to static efficiency, n_th so P3 is matched given rotor and stator KO losses (100 iterations)
            3rd loop: Stator exit pressure iterated until P2 convergence given KO losses (100 iterations)

    M_inlet set in function call!

    Returns a tuple in the order of OUTPUT_NAMES:
        T03, P03, eta_tt, eta_ts, W, A2, A3, h2, h3,           (exit total T/P, efficiencies, work, areas, heights)
        Y_s, Y_r, alpha2, beta2, beta3,                         (KO loss coefficients, flow angles in deg)
        M2, M2R, M3, M3R,                                       (Mach: stator exit abs/rel, rotor exit abs/rel)
        P2, T2, T3, P02, T02,                                   (static P2, T2, T3; total P02, T02)
        alpha3,                                                 (absolute flow angle at rotor exit, deg)
        N_rpm, r_mean3, A1,                                     (shaft speed [rpm], rotor exit mean radius [m], stator inlet annulus area [m^2])
        AN2_1, AN2_2, AN2_3,                                    (A*N^2 at stator inlet, stator exit, rotor exit [m^2 rpm^2])
        sol                                                     (dict with every intermediate result)
    If either loop fails to converge within 100 iterations (or the stage is non-physical), every numeric entry is NaN and sol is {}.
    """

    # Geometry imports and definition of output vectors
    nan_out = (np.nan,) * (len(OUTPUT_NAMES) - 1) + ({},)
    geom_s = {**DEFAULT_GEOM_STATOR, **(geom_s or {})}
    geom_r = {**DEFAULT_GEOM_ROTOR, **(geom_r or {})}
    loss_select = DEFAULT_LOSSES if loss_select is None else loss_select

    # Inlet fluid properties and definitions
    fld = 'Air'
    R = 287.05 # Gas law constant
    Cp1 = PropsSI('C', 'T', T01, 'P', P01, fld) # Specific heat at constant pressure (J/(kg*K))
    gamma = Cp1 / (Cp1 - R) # Ratio of specific heats
    g1 = gamma / (gamma - 1) # Compute g, common exponent for isentropic relations

    # For cooling we assume that flow is added after each blade row, instead of taken from the core
    mdot_cool = mdot_cool_s + mdot_cool_r # Total cooling mdot, kg/s
    mdot_total_1 = mdot_core # Total core mdot entering stator (Station 1), kg/s
    mdot_total_2 = mdot_total_1 + mdot_cool_s # Total core mdot exiting stator (Station 2), kg/s
    mdot_total_3 = mdot_core + mdot_cool # Total core mdot exiting rotor (Station 3), kg/s

    # Inlet conditions
    T1 = T01 / (1 + (gamma - 1) / 2 * M_inlet ** 2) # Inlet static temperature, K
    V1 = M_inlet * np.sqrt(gamma * R * T1) # Inlet velocity, m/s
    if phi is not None:
        V2x = phi * U # Definition of axial flow velocity at stator exit, given flow coefficient
    P1 = P01 / (1 + (gamma - 1) / 2 * M_inlet ** 2) ** (g1) # Static pressure at inlet

    # Isentropic exit temperature
    T3s = T01 * (P3 / P01) ** ((gamma - 1) / gamma)
    Cp3 = PropsSI('C', 'T', T3s, 'P', P3, fld)

    # Arguments for the _evaluate function, which performs one full pass of the stage for a given assumed efficiency n_th
    args = (T01, P01, P3, reac, U, gamma, R, Cp1, Cp3, T3s, V1, V2x, P1, fld,
            mdot_total_2, mdot_total_3, r_mean, geom_s, geom_r, loss_select) # Aruments for _evaluate
    u3_state = {} # Vector to hold guesses/converged U3 values

    # AI Assisted with this convergence function for compactness, logic was all Team 21 original
    def err(n): # Evaluate the relative error in exit static pressure for a given assumed efficiency n_th
        try:
            result = _evaluate(n, *args, u3_state) # Evaluate the stage for the given efficiency n_th
        except Exception:      # KO model raised (invalid inputs) -> treat as non-physical
            if debug:          # debug=True prints the real error instead of silently returning NaN
                traceback.print_exc()
            return None, None
        if result is None:
            return None, None
        return (result['P3_calc'] - P3) / P3, result # Returns % divergence in pressure calc at rotor exit, and total stage-wise results

    # ---------------- OUTER LOOP: bisection on n_th ----------------
    lo, hi = 0.50, 0.99 # Minimum and maximum stage n_ts to consider
    e_lo, _ = err(lo) # Runs the _evaluate function for the lower bound of efficiency
    e_hi, _ = err(hi) # Runs the _evaluate function for the upper bound of efficiency
    if e_lo is None or e_hi is None or e_lo * e_hi > 0: # Checks if the error at the lower and upper bounds have the same sign or if either is None
        return nan_out

    # Binary search algorithm to converge on rotor exit pressure
    sol = None
    for i in range(MAX_ITER): # Outer loop to converge on the assumed stage efficiency n_th
        mid = 0.5 * (lo + hi) # Definies the midpoint of the lower and upper bounds of efficiency
        e_mid, res = err(mid) # Runs the _evaluate function for the midpoint of efficiency
        if e_mid is None: # If no valid solution
            return nan_out
        if abs(e_mid) < TOL_P3: # If tolerance met for pressure convergence
            sol = res
            break
        if e_lo * e_mid < 0: # If error at mid point is different sign than error at low point
            hi = mid # Lower upper bound (solution of n_ts is between current low and mid point)
        else: # Opposite conditional as above
            lo, e_lo = mid, e_mid
    if sol is None:
        return nan_out

    rho1 = PropsSI('D', 'T', T1, 'P', P1, fld)       # stator inlet static density
    A1 = mdot_total_1 / (rho1 * V1)                    # stator inlet annulus area

    # Solves for height at stator inlet given mean-line definition
    residual1 = lambda x: blade_dim_func(x,r_mean) - A1
    solution = root_scalar(residual1,bracket=(0,0.20),method='brentq') # Solves for half height of blade given A2
    h1 = 2*solution.root

    r_tip1 = r_mean + h1/2
    r_hub1 = r_mean - h1/2

    # Outputting properties
    A2, A3 = sol['A2'], sol['A3']                    # stator exit / rotor exit annulus areas
    h2, h3 = sol['h2'], sol['h3']                    # stator / rotor blade heights
    r_hub2 = sol['r_hub2']                                  # stator hub radius
    r_tip2 = sol['r_tip2']                                  # stator tip radius
    r_hub3 = sol['r_hub3']                                  # rotor hub radius
    r_tip3 = sol['r_tip3']                                  # rotor tip radius
    N_rpm = sol['N_rpm']       # single shaft speed [rpm]

    # Store all AN^2 values
    AN2_1, AN2_2, AN2_3 = A1 * N_rpm**2, A2 * N_rpm**2, A3 * N_rpm**2   # [m^2 rpm^2]
    sol.update(A1=A1, AN2_1=AN2_1, AN2_2=AN2_2, AN2_3=AN2_3, T1=T1, P1=P1, V1=V1)

    # AI Assisted to find AN^2 violations:
    # 
    # Designs that exceed the limit are NO LONGER omitted: they are returned like any other design and flagged here,
    # so they can still be contoured. The caller decides what to do with them (sol['an2_violated'], sol['an2_over']). 
    over = [] if AN2_max is None else [(name, val) for name, val in (("stator inlet", AN2_1), ("stator exit", AN2_2), ("rotor exit", AN2_3))
                                       if val > AN2_max]
    sol['an2_violated'] = bool(over)
    sol['an2_over'] = [name for name, _ in over]
    if over and debug:
        print("Note: AN2 limit " + f"{AN2_max:.3e}" + " exceeded at " + ", ".join(f"{n} ({v:.3e})" for n, v in over))

    # Final otuput formatting
    T03, W, T3 = sol['T03'], sol['W'], sol['T3']

    Cp3 = PropsSI('C', 'T', T3, 'P', P3, fld) # Update rotor exit specific heat
    gamma3 = (Cp3 / (Cp3 - R)) # Rotor exit gamma
    g3 = gamma3 / (gamma3 - 1) # Rotor exit g
    P03 = P3 * (T03 / T3) ** g3   # exit total pressure implied by losses
    sol['P03'] = P03   # keep the exit total pressure in the results dict too

    a3s = PropsSI('A', 'T', T3s, 'P', P3, fld) # speed of sound at rotor exit isentropic static conditions

    s01 = PropsSI('S','T',T01,'P',P01,fld)
    T3s = PropsSI('T','S',s01,'P',P3,fld) # Entropy based determination of static exit temperature, K
    h01 = PropsSI('H', 'T', T01, 'P', P01, fld) # Update inlet enthalpy
    h03 = PropsSI('H', 'T', T03, 'P', P03, fld) # Update rotor exit enthalpy
    h3s = PropsSI('H', 'T', T3s, 'P', P3, fld) # Update rotor exit isentropic enthalpy
    h03ss = PropsSI('H','S',s01,'P',P03,fld)
    # Efficiencies use the rotor work W = h02 - h03 (the stator coolant-mixing drop h01 - h02 is not work)
    eta_tt = W / (h01 - h03ss) # Total-to-total efficiency
    eta_ts = W / (h01 - h3s) # Total-to-static efficiency

    return (T03, P03, eta_tt, eta_ts, W, 
            A1, sol['A2'], sol['A3'], h1, sol['h2'], sol['h3'],
            sol['Y_s'], sol['Y_r'], sol['alpha2'], sol['beta2'], sol['beta3'],
            sol['M2'], sol['M2R'], sol['M3'], sol['M3R'],
            sol['P2'], sol['T2'], sol['T3'], sol['P02'], sol['T02'],
            sol['T02R'], sol['T03R'], sol['P02R'], sol['P03R'], 
            sol['alpha3'],
            N_rpm, sol['U_rotor'], 
            r_hub1, r_tip1, 
            r_hub2, r_tip2, 
            r_hub3, r_tip3,
            AN2_1, AN2_2, AN2_3, 
            sol['sc_opt_s'], sol['sc_opt_r'], sol['psi'], 
            sol['lambda_s'],sol['lambda_r'], sol)