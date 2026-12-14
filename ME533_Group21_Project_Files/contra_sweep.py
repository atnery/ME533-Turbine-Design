# Sweep inputs for two stage contra-rotating turbine and find highest TT efficiency
# Andreew Nery

import os
import numpy as np
from multiprocessing import Pool
from functools import partial
from itertools import product

from two_stage_contra import two_stage_contra
from report import print_report, write_csv

# Design limits and KO model ranges
LIMITS = dict(
    xi=(-0.4, 1.0), # KO range forbeta1/alpha2
    turning=(40.0, 120.0), # AM data range
    exit=(40.0, 75.0), # AM data range
    AN2=3.2e7, # Design limit, m^2 rpm^2
    U_mean=500.0, # Design limit, m/s
    hub_tip=(0.7, 0.94), # Design limit
)


def evaluate(x, geom, T01, P01, mdot, P0_Pe, fluid):
    try:
        return two_stage_contra(*x, geom, T01, P01, mdot, P0_Pe, fluid)
    except (ValueError, RuntimeError):
        return None


def angles_ok(o):
    # Check velocity triangles against KO ranges
    xi, turn, ex = LIMITS["xi"], LIMITS["turning"], LIMITS["exit"]
    return (np.all((o["xi"] >= xi[0]) & (o["xi"] <= xi[1]))
            and np.all((o["turning"] >= turn[0]) & (o["turning"] <= turn[1]))
            and np.all((o["exit_deg"] >= ex[0]) & (o["exit_deg"] <= ex[1])))


def limits_ok(o):
    # Check against design limits
    ht = LIMITS["hub_tip"]
    return (max(o["AN2_r1"], o["AN2_r2"]) <= LIMITS["AN2"]
            and max(abs(o["U1"]), abs(o["U2"])) <= LIMITS["U_mean"]
            and ht[0] <= min(o["hub_tip"]) and max(o["hub_tip"]) <= ht[1])


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    # Operating conditions and geometry
    fluid = "air"
    T01 = 1850
    P01 = 20e5
    P0_Pe = 4.1
    mdot = 30.0

    geom = (1.5, 0.2, 0.8, 0.01, False, 0.05) # Blade geometric ratios: h/c, tmax/c, bx/c, clr/h, shrouded, te/o

    # Sweep ranges
    phi1_range = np.linspace(0.3, 0.9, 5)
    psi1_range = np.linspace(1.0, 3.0, 6)
    R1_range = np.linspace(0.0, 1.0, 11)
    R2_range = np.linspace(0.0, 1.0, 11)
    exit_range = np.radians(np.linspace(0, 0, 1))
    rpm1_range = np.linspace(14000, 24000, 6)

    grid = list(product(phi1_range, psi1_range, R1_range, R2_range, exit_range))

    # Check velocity triangles
    cands = []
    n_fail = 0
    n_invalid = 0
    for x in grid:
        try:
            ang = two_stage_contra(*x, rpm1_range[0], geom, T01, P01, mdot, P0_Pe, fluid, angles_only=True)
        except (ValueError, ZeroDivisionError):
            n_fail += 1
            continue
        if angles_ok(ang):
            cands.append(x)
        else:
            n_invalid += 1
    print(f"{len(grid)} grid points, {len(cands)} pass angle checks")
    cands = [x + (rpm1,) for x in cands for rpm1 in rpm1_range]

    # Run full stage analysis in parallel
    with Pool() as pool:
        results = pool.map(partial(evaluate, geom=geom, T01=T01, P01=P01, mdot=mdot,
                                   P0_Pe=P0_Pe, fluid=fluid), cands)

    # Find highest TT efficiency
    best = None
    for (phi1, psi1, R1, R2, exit_swirl, rpm1), out in zip(cands, results):
        if out is None:
            n_fail += 1
            continue
        eta_tt = out["report"]["stage"]["eta_tt"]
        if not (limits_ok(out) and np.isfinite(eta_tt)):
            n_invalid += 1
            continue
        if best is None or eta_tt > best["eta_tt"]:
            best = dict(out, eta_tt=eta_tt, phi1=phi1, psi1=psi1, R1=R1, R2=R2,
                        exit_deg_swirl=np.degrees(exit_swirl), rpm1=rpm1)

    # Print results
    print(f"Infeasible/failed points: {n_fail}")
    print(f"Outside valid range: {n_invalid}")
    if best is None:
        print("No valid design point found")
        return
    print_report(best["report"])
    write_csv(best["report"], "two_stage_contra.csv")
    print(f"Best eta_tt = {best['eta_tt']:.4f} (eta_ts = {best['eta_ts']:.4f}) at phi1 = {best['phi1']:.3f}, "
          f"psi1 = {best['psi1']:.3f}, R1 = {best['R1']:.2f}, R2 = {best['R2']:.2f}, rpm1 = {best['rpm1']:.0f}")


if __name__ == "__main__":
    main()