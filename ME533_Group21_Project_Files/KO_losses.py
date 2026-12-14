# Kacker-Okapuu turbine loss model
# Rugved Dikay
import numpy as np

def aungier_fits(exit_angle, s_c):
    # Curve fits from Aungier for AM data
    alpha2p = 90 - exit_angle

    # Nozzle
    sc_min_n = 0.46 + alpha2p / 77.0 if alpha2p <= 30.0 else 0.614 + alpha2p / 130.0
    X_n = s_c - sc_min_n
    n_n = 1.0 + alpha2p / 30.0
    A_n = 0.025 + (27.0 - alpha2p) / 530.0 if alpha2p <= 27.0 else 0.025 + (27.0 - alpha2p) / 3085.0
    B_n = 0.1583 - alpha2p / 1640.0
    C_n = 0.08 * ((alpha2p / 30.0)**2 - 1.0)
    Yp_nozzle = A_n + B_n * X_n**2 + C_n * X_n**3 if alpha2p <= 30.0 else A_n + B_n * abs(X_n)**n_n

    # Impulse
    sc_min_i = 0.224 + 1.575 * (alpha2p / 90.0) - (alpha2p / 90.0)**2
    X_i = s_c - sc_min_i
    A_i = 0.242 - alpha2p / 151.0 + (alpha2p / 127.0)**2
    B_i = 0.3 + (30.0 - alpha2p) / 50.0 if alpha2p <= 30.0 else 0.3 + (30.0 - alpha2p) / 275.0
    C_i = 0.88 - alpha2p / 42.4 + (alpha2p / 72.8)**2
    Yp_impulse = A_i + B_i * X_i**2 - C_i * X_i**3

    return Yp_nozzle, Yp_impulse


def ko_losses(V, G, F, B, E, loss_select):
    # Unpack inputs
    (in_speed, angle_in, in_p0, in_p,
     out_speed, angle_out, out_p0, out_p) = V
    (chord, tMax, rHub, rTip, axialChord, height, tClearance, s_c, t_o) = G
    aIn, aOut, rhoOut, muOut, g = F
    b_type, shrouded = B
    dh0 = E

    # Initialize outputs
    Y_profile = 0.0
    Y_secondary = 0.0
    Y_clearance = 0.0
    Y_trailing_edge = 0.0
    Y_shock = 0.0

    # Check inputs
    if len(loss_select) == 0 or any(s not in (1, 2, 3, 4) for s in loss_select):
        raise ValueError("loss_select must contain values from 1 to 4.")
    b_type = str(b_type).lower()
    if b_type not in ("stator", "rotor"):
        raise ValueError("B type must be 'stator' or 'rotor'.")

    # Mach numbers
    M_in = in_speed / aIn
    M_out = out_speed / aOut
    M_out_sub = min(M_out, 1.0)

    # Re correction
    Re = rhoOut * out_speed * chord / muOut
    if Re < 2e5:
        fRe = (Re / 2e5) ** (-0.4)
    elif Re <= 1e6:
        fRe = 1.0
    else:
        fRe = (Re / 1e6) ** (-0.2)

    # Mach corrections
    if M_out_sub < 0.2:
        K1 = 1.0
    else:
        K1 = 1 - 1.25 * (M_out_sub - 0.2)
    K2 = min(M_in / M_out_sub, 1.0) ** 2
    Kp = 1 - K2 * (1 - K1) # M_out_sub used to prevent negative coefficient for profile loss

    # Supersonic exit correction
    fMa = 1.0 if M_out <= 1 else 1 + 60 * (M_out - 1) ** 2

    # Blade loading parameters
    alpha1 = np.radians(angle_in) # Inlet angle
    alpha2 = np.radians(angle_out) # Exit angle
    beta1 = alpha1 # Assuming zero incidence for blades
    alphaMean = np.arctan(0.5 * (np.tan(alpha1) - np.tan(alpha2)))
    CL_sc = 2 * np.cos(alphaMean) * (np.tan(alpha1) + np.tan(alpha2))
    Z = CL_sc ** 2 * np.cos(alpha2) ** 2 / np.cos(alphaMean) ** 3

    # Profile loss and shock loss
    if 1 in loss_select:
        ratio = max(beta1 / alpha2, 0.0)
        
        Yp_nozzle, Yp_impulse = aungier_fits(angle_out, s_c)

        YpPrime = ((Yp_nozzle + ratio * abs(ratio) * (Yp_impulse - Yp_nozzle))
                   * ((tMax / chord) / 0.20) ** (ratio))

        # Shock loss
        rh_rt = max(rHub / rTip, 0.5) # Fig. 6 data range
        
        if b_type == "rotor":
            fHub = 1 + 6.0979 * max(0.9425 - rh_rt, 0.0) ** 2 # Fig. 6 digital curve fit
        else:
           fHub = 1 + 3.6491 * max(0.7723 - rh_rt, 0.0) ** 1.6809 # Fig. 6 digital curve fit

        shockTerm = 0.75 * max(fHub * M_in - 0.40, 0.0) ** 1.75
        
        if shockTerm > 0:
            qIn = in_p0 - in_p
            qOut = out_p0 - out_p
            if qIn <= 0 or qOut <= 0:
                raise ValueError("Invalid stagnation-to-static pressure difference.")
            Yshock = shockTerm  * (rHub / rTip) * (qIn / qOut)
        else:
            Yshock = 0.0

        Y_profile = 0.914 * ((2 / 3) * YpPrime * Kp + Yshock)
        
        # Reynolds and Mach corrections apply to profile loss
        Y_profile = fRe * fMa * Y_profile
        Y_shock = fRe * fMa * 0.914 * Yshock

    # Secondary losses
    if 2 in loss_select:
        K3 = (axialChord / height) ** 2
        Ks = 1 - K3 * (1 - Kp)
        AR = height / chord
        if AR < 2:
            fAR = (1 - 0.25 * np.sqrt(2 - AR)) / AR
        else:
            fAR = 1 / AR
        Y_S_AMDC = 0.0334 * fAR * Z * np.cos(alpha2) / np.cos(beta1)
        Y_secondary = 1.2 * Ks * Y_S_AMDC

    # Tip clearance losses
    if 3 in loss_select:
        if b_type == "stator":
            Bclearance = 0.0
        elif shrouded:
            Bclearance = 0.37
        else:
            Bclearance = 0.0
        
        Y_clearance = (Bclearance * Z * (chord / height) * (tClearance / chord) ** 0.78)
        
        if b_type == "rotor" and not shrouded:
            dEta = 0.93 * tClearance / (height * np.cos(alpha2)) * rTip / (0.5 * (rHub + rTip)) # Efficiency correction
            Y_clearance = out_p0 * (np.exp(dEta * dh0 * rhoOut / out_p) - 1) / (out_p0 - out_p) # Convert efficiency to loss coefficient with entropy

    # Trailing edge
    if 4 in loss_select:
        M_te = min(M_out, 1.0) # Held at M=1 when supersonic, fMa adds the rest

        # Fig. 14 digital curve fits
        dPhi2Reaction = 1.5702*t_o**2 - 2.5076*t_o**3 + 1.9376*t_o**4
        dPhi2Impulse  = 0.8385*t_o**2 - 1.4096*t_o**3 + 1.1127*t_o**4

        ratio = beta1 / alpha2
        dPhi2 = dPhi2Reaction + ratio * abs(ratio) * (dPhi2Impulse - dPhi2Reaction)
        
        if dPhi2 < 0 or dPhi2 >= 1:
            raise ValueError("Invalid trailing-edge empirical coefficient.")
        
        num = (1 - (g-1)/2 * M_te**2 * (1 / (1 - dPhi2) - 1))**(-g/(g-1)) - 1
        den = 1 - (1 + (g-1)/2 * M_te**2)**(-g/(g-1))
        Y_trailing_edge = num/den
    
    # Total loss coefficient
    Y_total = Y_profile + Y_secondary + Y_clearance + Y_trailing_edge

    return Y_total, Y_profile, Y_secondary, Y_clearance, Y_trailing_edge, Y_shock