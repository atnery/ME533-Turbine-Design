# Geometry convergence loop: meanline <-> airfoil
#
# The meanline assumes three blade-shape ratios (t_max/c, axial chord/c, te/o). The airfoil built from the
# meanline's sizing has its own values of those ratios. This loop feeds the airfoil's values back into the
# meanline and repeats until the two agree, so the final design is self-consistent:
#
#     meanline (assumed ratios) -> blade sizing -> airfoil -> achieved ratios -> meanline (updated ratios) -> ...
#
# The airfoil is built only from the meanline's sizing (angles, chord, pitch) and the airfoil settings in `row_opts`
# (stagger, LE wedge, LE radius). It is NOT built from the starting t_max/c, ax/c or te/o assumptions, so the loop
# moves the meanline to the airfoil and never bends the airfoil to the assumptions.
#
# Called by design_point_picker.py and geometry_optimizer.py. Nothing is written to the final CSV until the loop
# has converged.

# Library imports
import math
import os
import shutil
import tempfile

# Airfoil designer version that can take in geometric inputs
import airfoil_designer_2 as ad

ROWS = ("stator", "rotor")
GEOM_KEYS = {"t_c": "tmax_over_c", "ax_c": "ax_over_c", "t_o": "te_over_o"}   # airfoil output -> meanline geom key
TE_OVER_O_MAX = 0.4                                                           # KO trailing-edge loss validity limit
THICK_WARN = 0.35                                                             # warn above this t_max/c


def converge_design(reac, phi, cfg, final_path, export_fn, tol=0.005, max_iter=15, relax=1.0,
                    airfoil_points=None, write_unconverged=False, verbose=True,
                    row_opts=None, start_ratios=None, workdir=None, iterate=True):
    """Iterate meanline and airfoil until the geometry ratios agree.

    reac, phi       design point
    cfg             meanline settings (as for export_design_csv); geom_s / geom_r hold h_over_c, which is NOT changed
                    here, and the starting t_max/c, ax/c, te/o
    final_path      where the converged CSV is written (None -> keep nothing, just return the results)
    export_fn       export_design_csv(reac, phi, cfg, path): runs the meanline and writes the CSV
    tol             converged when every ratio of both rows changes by less than this fraction (0.005 = 0.5 %)
    max_iter        iteration limit
    relax           update factor: 1.0 = use the airfoil value directly, <1 damps an oscillating loop
    airfoil_points  optional {"stator": {"S2": [x, y]}, "rotor": {...}} control points kept on every pass
    write_unconverged  also write the CSV if the limit is reached without converging (default: no CSV)
    row_opts        optional {"stator": {...}, "rotor": {...}} extra airfoil_designer.blade_inputs() settings per row
                    (stagger, gamma_offset, dB1, le_r_over_c)
    start_ratios    optional {"stator": {t_max/c, ax/c, te/o}, "rotor": {...}} to start from (warm start)
    workdir         folder for the temporary CSV (default: a new temp folder, returned as `tmpdir`)
    iterate         False -> one meanline pass and one airfoil, no feedback (the meanline keeps the ratios in cfg);
                    the CSV is then written as soon as that pass succeeds

    Returns a dict: converged, iterations, error (None or text), history, geom_s, geom_r (the ratios used by the
    last meanline run), info (export_fn result of the last run), airfoil ({row: {"inputs", "params"}} of the last
    pass), design (CSV contents of the last run), csv_path (final CSV, or a temporary one that exists until
    `tmpdir` is deleted), tmpdir.
    """
    max_iter = max_iter if iterate else 1
    geoms = {"stator": dict(cfg["geom_s"]), "rotor": dict(cfg["geom_r"])}
    for r, ratios in (start_ratios or {}).items():
        geoms[r].update(ratios)

    tmpdir = workdir or tempfile.mkdtemp(prefix="converge_")
    tmp_csv = os.path.join(tmpdir, "iteration.csv")
    history, converged, error, info, design, airfoil = [], False, None, None, None, {}
    points = airfoil_points or {}
    used = {r: dict(geoms[r]) for r in ROWS}

    for it in range(1, max_iter + 1):
        used = {r: dict(geoms[r]) for r in ROWS}              # ratios the meanline runs with on this pass

        # 1. Meanline with the current ratios (sizes the blades and writes the CSV the airfoil reads)
        try:
            info = export_fn(reac, phi, dict(cfg, geom_s=used["stator"], geom_r=used["rotor"]), tmp_csv)
        except Exception as e:
            error = f"meanline failed on iteration {it}: {e}"
            break
        design = ad.read_design_csv(tmp_csv)

        # 2. Airfoil for each row, and the ratios it actually achieves
        achieved, rec, airfoil = {}, {"iter": it, "eta_ts": info["best"]["eta_ts"], "rows": {}}, {}
        try:
            for row in ROWS:
                opts = dict(le_r_over_c=ad.LE_R_OVER_C, **(row_opts or {}).get(row, {}))
                inp = ad.blade_inputs(design, row, None, **opts)       # te_over_o=None -> TE at the minimum thickness
                _, params = ad.airfoil(**inp, **points.get(row, {}))
                airfoil[row] = {"inputs": inp, "params": params}
                achieved[row] = {GEOM_KEYS[k]: params[k] for k in GEOM_KEYS}
                s_cos = inp["s"] * math.cos(math.radians(inp["Bg"]))
                rec["rows"][row] = dict(achieved[row], throat_ratio=params["o_act"] / s_cos)   # airfoil throat / meanline throat
        except (RuntimeError, ValueError) as e:
            error = f"{row} airfoil failed on iteration {it}: {e}"
            break
        if any(a["te_over_o"] > TE_OVER_O_MAX for a in achieved.values()):
            bad = [r for r in ROWS if achieved[r]["te_over_o"] > TE_OVER_O_MAX][0]
            error = f"{bad} te/o = {achieved[bad]['te_over_o']:.2f} exceeds the KO limit of {TE_OVER_O_MAX} (iteration {it})"
            break

        # 3. Compare with what the meanline assumed
        change = max(abs(achieved[r][k] - used[r][k]) / abs(used[r][k]) for r in ROWS for k in GEOM_KEYS.values())
        rec["change"] = change
        history.append(rec)
        if verbose:
            _print_iteration(rec)
        if not iterate:
            break                                             # single pass: no feedback
        if change < tol:
            converged = True
            break

        # 4. Feed the airfoil's ratios back into the meanline for the next pass
        for r in ROWS:
            for k in GEOM_KEYS.values():
                geoms[r][k] = used[r][k] + relax * (achieved[r][k] - used[r][k])

    result = dict(converged=converged, iterations=len(history), error=error, history=history,
                  geom_s=used["stator"], geom_r=used["rotor"], info=info, airfoil=airfoil, design=design,
                  csv_path=tmp_csv, tmpdir=tmpdir, single_pass=not iterate)

    # CSV only once converged (or on request, if the limit was hit)
    if final_path and info is not None and error is None and (converged or write_unconverged or not iterate):
        folder = os.path.dirname(final_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        shutil.copyfile(tmp_csv, final_path)
        result["csv_path"] = final_path

    if verbose:
        if error:
            print(f"  Convergence stopped: {error}")
        elif not iterate:
            print("  Single pass (convergence off): the meanline kept the assumed ratios; the airfoil ratios above are for comparison.")
        elif converged:
            print(f"  Converged in {len(history)} iteration(s) (all ratios within {tol:.1%}).")
            for r in ROWS:
                if history[-1]["rows"][r]["tmax_over_c"] > THICK_WARN:
                    print(f"  Warning: {r} t_max/c = {history[-1]['rows'][r]['tmax_over_c']:.2f} is unusually thick - "
                          f"the automatic airfoil is probably not realistic; tune it in airfoil_designer_2.py.")
        else:
            print(f"  NOT converged after {max_iter} iterations (last change {history[-1]['change']:.1%}).")
    return result


def _print_iteration(rec):
    """One console line per pass: airfoil ratios per row, throat check, change, and eta_ts."""
    parts = []
    for row in ROWS:
        a = rec["rows"][row]
        parts.append(f"{row[:3]} t/c {a['tmax_over_c']:.3f} ax/c {a['ax_over_c']:.3f} te/o {a['te_over_o']:.3f} "
                     f"o/o_ml {a['throat_ratio']:.3f}")
    print(f"  iter {rec['iter']:2d}: " + " | ".join(parts) + f" | change {rec['change']:.2%} | eta_ts {rec['eta_ts']:.4f}")