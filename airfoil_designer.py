import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox
from matplotlib.widgets import Button
from datetime import datetime
import json

def airfoil(B1, B2, Bg, s, c, gamma, R1, dB1, R2, dB2, S2=None, S4=None, P2=None, P3=None):
    B1, B2, Bg, gamma = 90 - B1, 90 - B2, 90 - Bg, 90 - gamma # Convert to tangential angle convention
    B1, B2, Bg, gamma, dB1, dB2 = np.radians([B1, B2, Bg, gamma, dB1, dB2]) # Convert to radians
    
    bx = c * np.sin(gamma) + R1 * (1 - np.sin(B1)) + R2 * (1 - np.sin(B2)) # Axial chord
    H = c * np.cos(gamma) + R1 * np.cos(B1) - R2 * np.cos(B2) # Tangential height
    o = s * np.sin(Bg) # Throat

    # Defining points
    P1 = R1 * (1 + np.cos(B1 + 0.5 * dB1)), H - R1 * np.sin(B1 + 0.5 * dB1), np.tan(0.5 * np.pi - B1 - 0.5 * dB1)
    P4 = bx - R2 * (1 + np.cos(B2 + 0.5 * dB2)), -R2 * np.sin(B2 + 0.5 * dB2), np.tan(B2 + 0.5 * dB2 - 0.5 * np.pi)
    S1 = R1 * (1 - np.cos(B1 - 0.5 * dB1)), H + R1 * np.sin(B1 - 0.5 * dB1), np.tan(0.5 * np.pi - B1 + 0.5 * dB1)
    S5 = bx - R2 * (1 - np.cos(B2 - 0.5 * dB2)), R2 * np.sin(B2 - 0.5 * dB2), np.tan(B2 - 0.5 * dB2 - 0.5 * np.pi)

    # Pressure surface
    x_pressure, y_pressure = zip(*[p[:2] for p in [P1, P2, P3, P4] if p is not None])
    cubic_P = CubicSpline(x_pressure, y_pressure, bc_type=((1, P1[2]), (1, P4[2])))
    x_P = np.linspace(P1[0], P4[0], 200)
    y_P = cubic_P(x_P)

    # Suction surface
    Gam = np.radians(20)
    err = 1
    n = 1
    while err > 1e-6:
        S3 = P4[0] - o * np.cos(Gam + B2 - 0.5 * dB2), P4[1] + s - o * np.sin(Gam + B2 - 0.5 * dB2), np.tan(Gam + B2 - 0.5 * dB2 - 0.5 * np.pi)
        
        x_suction, y_suction = zip(*[p[:2] for p in [S1, S2, S3, S4, S5] if p is not None])
        cubic_S = CubicSpline(x_suction, y_suction, bc_type=((1, S1[2]), (1, S5[2])))
        x_S = np.linspace(S1[0], S5[0], 100)
        y_S = cubic_S(x_S)

        width = lambda z: np.hypot(z - P4[0], cubic_S(z) - P4[1] - s)
        i = width(x_S).argmin()
        x_t = minimize_scalar(width, bounds=(x_S[max(i - 1, 0)], x_S[min(i + 1, len(x_S) - 1)]), method="bounded").x
        Gam_act = np.arctan(cubic_S(x_t, 1)) + 0.5 * np.pi - B2 + 0.5 * dB2

        err = abs(Gam_act - Gam)
        Gam = Gam_act if Gam_act >= 0 else 0.5 * Gam
        Gam = min(Gam, 0.475 * np.pi - B2 + 0.5 * dB2)
        
        n += 1
        if n > 100:
            raise RuntimeError("Failed to converge on uncovered turning in less than 100 iterations.")

    # Fine suction surface
    x_S = np.linspace(S1[0], S5[0], 200)
    y_S = cubic_S(x_S)

    # Leading edge radius
    phi_LE = np.linspace(B1 + 0.5 * dB1 - np.pi, B1 - 0.5 * dB1, 50)
    x_LE = R1 * (1 - np.cos(phi_LE))
    y_LE = H + R1 * np.sin(phi_LE)

    # Trailing edge radius
    phi_TE = np.linspace(B2 + 0.5 * dB2 - np.pi, B2 - 0.5 * dB2, 50)
    x_TE = bx - R2 * (1 - np.cos(phi_TE))
    y_TE = R2 * np.sin(phi_TE)

    # Throat location and width
    t_S = (x_t, cubic_S(x_t))
    t_P = (P4[0], P4[1] + s)      
    o_act = width(x_t)

    # Passage width
    d = np.hypot(x_P[:,None] - x_S[None,:], y_P[:,None] + s - y_S[None, :])
    p_width = d.min(axis=1)

    # Curvature
    K_S = (-cubic_S(x_S, 2) / (1 + cubic_S(x_S, 1)**2)**(3/2)) * c
    K_P = (cubic_P(x_P, 2) / (1 + cubic_P(x_P, 1)**2)**(3/2)) * c

    # Geometric ratios
    thickness = np.hypot(x_S[:,None] - x_P[None,:], y_S[:,None] - y_P[None,:]).min(axis=1)
    t_max = thickness.max()
    t_c = t_max / c
    ax_c = bx / c
    t_o = 2 * R2 / o_act

    x = np.concatenate((x_LE[::-1], x_P[1:], x_TE[1:], x_S[::-1][1:]))
    y = np.concatenate((y_LE[::-1], y_P[1:], y_TE[1:], y_S[::-1][1:]))
    per = np.sum(np.hypot(np.diff(x), np.diff(y)))

    # Output dicts
    profile = {"x_S": x_S, "y_S": y_S, "x_P": x_P, "y_P": y_P, "x_LE": x_LE, "y_LE": y_LE, "x_TE": x_TE, "y_TE": y_TE, "t_S": t_S, "t_P": t_P}
    params = {"p_width": p_width, "K_S": K_S, "K_P": K_P, "per": per, "Gam": Gam, "bx": bx, "o_act": o_act, "t_max": t_max, "t_c": t_c, "ax_c": ax_c, "t_o": t_o}
    points = {"P1": P1, "P2": P2, "P3": P3, "P4": P4, "S1": S1, "S2": S2, "S3": S3, "S4": S4, "S5": S5}

    return profile, params, points


B1, B2 = 30, 60
Bg = 58
s, c = 19, 25 
gamma = 30
R1, dB1 = 2, 50
R2, dB2 = 0.4, 2
pts = {}#{"S4": [0.75, 0.25]}# {"S2": [0.7665, 1.8885], "S4": [1.7436, 0.2564], "P2": [0.7983, 1.2062]} # "P3": [1.5, 0.5],  

profile, params, points = airfoil(B1, B2, Bg, s, c, gamma, R1, dB1, R2, dB2, **pts)

x_S, y_S, x_P, y_P, x_LE, y_LE, x_TE, y_TE, t_S, t_P = [profile[k] for k in ["x_S", "y_S", "x_P", "y_P", "x_LE", "y_LE", "x_TE", "y_TE", "t_S", "t_P"]]
p_width, K_S, K_P, per, Gam, bx, o_act, t_max, t_c, ax_c, t_o = [params[k] for k in ["p_width", "K_S", "K_P", "per", "Gam", "bx", "o_act", "t_max", "t_c", "ax_c", "t_o"]]
P1, P2, P3, P4, S1, S2, S3, S4, S5 = [points[k] for k in ["P1", "P2", "P3", "P4", "S1", "S2", "S3", "S4", "S5"]]

fig, ax = plt.subplot_mosaic([
    ["airfoil", "width"],
    ["airfoil", "curve"]
])
fig.subplots_adjust(left=0.25)

lines = [ax["airfoil"].plot(x_S, y_S, "tab:blue")[0], ax["airfoil"].plot(x_S, y_S + s, "tab:blue")[0],
         ax["airfoil"].plot(x_P, y_P, "tab:red")[0], ax["airfoil"].plot(x_P, y_P + s, "tab:red")[0],
         ax["airfoil"].plot(x_LE, y_LE, "tab:purple")[0], ax["airfoil"].plot(x_LE, y_LE + s, "tab:purple")[0],
         ax["airfoil"].plot(x_TE, y_TE, "tab:purple")[0], ax["airfoil"].plot(x_TE, y_TE + s, "tab:purple")[0],
         ax["airfoil"].plot([t_S[0], t_P[0]], [t_S[1], t_P[1]], "tab:green", linestyle="--")[0]]
markers = {n: ax["airfoil"].plot(*p, "ko", ms=7, picker=True)[0] for n, p in pts.items()}
labels = {n: ax["airfoil"].annotate(n, p, xytext=(5, 5), textcoords="offset points") for n, p in pts.items()}
ax["airfoil"].set_aspect("equal")
ax["airfoil"].grid()
ax["airfoil"].set_title("Airfoil")
ax["airfoil"].set_xlabel("Axial coordinate [mm]")
ax["airfoil"].set_ylabel("Tangential coordinate [mm]")

p_width_line = ax["width"].plot(x_P / bx, p_width / o_act)
ax["width"].set_title("Passage width")
ax["width"].set_xlabel("x / axial chord")
ax["width"].set_ylabel("Passage width / throat")
ax["width"].grid()

k_S_line, = ax["curve"].plot(x_S / bx, K_S, "tab:blue", label="Suction")
k_P_line, = ax["curve"].plot(x_P / bx, K_P, "tab:red", label="Pressure")
ax["curve"].axhline(0, color="k", lw=0.8)
ax["curve"].set_title("Curvature")
ax["curve"].set_xlabel("x / axial chord")
ax["curve"].set_ylabel("Curvature * chord")
ax["curve"].grid()
ax["curve"].legend()
ax["curve"].sharex(ax["width"])

dragging = None

def update(text=None):
    try:
        vals = {arg: float(box.text) for arg, box in text_boxes.items()}
    except ValueError:
        ax["airfoil"].set_title("Not a number")
        fig.canvas.draw_idle() 
        return
    
    try:
        new_profile, new_params, new_points = airfoil(**vals, **pts)
    except ValueError:
        ax["airfoil"].set_title("Invalid: points out of order") 
        fig.canvas.draw_idle()
        return
    except RuntimeError:
        ax["airfoil"].set_title("Invalid: failed to converge on uncovered turning")
        fig.canvas.draw_idle()
        return

    profile.update(new_profile)
    params.update(new_params)
    points.update(new_points)

    s = vals["s"]
    lines[0].set_data(profile["x_S"], profile["y_S"])
    lines[1].set_data(profile["x_S"], profile["y_S"] + s)
    lines[2].set_data(profile["x_P"], profile["y_P"])
    lines[3].set_data(profile["x_P"], profile["y_P"] + s)
    lines[4].set_data(profile["x_LE"], profile["y_LE"])
    lines[5].set_data(profile["x_LE"], profile["y_LE"] + s)
    lines[6].set_data(profile["x_TE"], profile["y_TE"])
    lines[7].set_data(profile["x_TE"], profile["y_TE"] + s)
    lines[8].set_data([profile["t_S"][0], profile["t_P"][0]], [profile["t_S"][1], profile["t_P"][1]])

    ax["airfoil"].set_title("Airfoil")

    p_width_line[0].set_data(profile["x_P"] / params["bx"], params["p_width"] / params["o_act"])
    ax["width"].relim()
    ax["width"].autoscale_view()

    k_S_line.set_data(profile["x_S"] / params["bx"], params["K_S"])
    k_P_line.set_data(profile["x_P"] / params["bx"], params["K_P"])
    ax["curve"].relim()
    ax["curve"].autoscale_view()

    info.set_text(
        f"Uncovered turning = {np.degrees(params['Gam']):.2f} deg\n"
        f"Throat width = {params['o_act']:.2f} mm\n"
        f"Max thickness = {params['t_max']:.2f} mm\n"
        f"Airfoil perimeter = {params['per']:.2f} mm\n"
        f"Max suction surface curvature = {params['K_S'].max():.2f}\n"
        f"t_max/c = {params['t_c'] * 100:.2f}%\n"
        f"bz/c = {params['ax_c']:.3f}\n"
        f"te/o = {params['t_o']:.3f}"
    )

    fig.canvas.draw_idle()

def on_press(event):
    global dragging
    
    if event.inaxes is not ax["airfoil"]:
        return
    
    for name, m in markers.items():
        if m.contains(event)[0]:
            dragging = name
            return

def on_move(event):
    if dragging is None or event.inaxes is not ax["airfoil"]:
        return
    
    pts[dragging] = [event.xdata, event.ydata]
    markers[dragging].set_data([event.xdata], [event.ydata])
    labels[dragging].xy = (event.xdata, event.ydata)

    update()

def on_release(event):
    global dragging
    if dragging is not None:
        sync_point_boxes(dragging)
        update()
    dragging = None

def set_point(name, k, text):
    try:
        pts[name][k] = float(text)
    except ValueError:
        ax["airfoil"].set_title("Not a number")
        fig.canvas.draw_idle()
        return
    markers[name].set_data([pts[name][0]], [pts[name][1]])
    labels[name].xy = tuple(pts[name])
    update()

def sync_point_boxes(name):
    for k, box in enumerate(point_boxes[name]):
        box.eventson = False
        box.set_val(f"{pts[name][k]:.4f}")
        box.eventson = True

def save_inputs(event):
    design = {
        "Inputs": {arg: float(box.text) for arg, box in text_boxes.items()},
        "Params": {arg: round(float(v), 4) for arg, v in params.items() if np.isscalar(v)},
        "Points": {name: [float(x), float(y)] for name, (x, y) in pts.items()}
    }
    name = f"blade_design_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(name, "w") as f:
        json.dump(design, f, indent=2)

    ax["airfoil"].set_title(f"Design saved to {name}")
    fig.canvas.draw_idle()

def save_profile(event):
    p = profile
    x = np.concatenate((p["x_LE"][::-1], p["x_P"][1:], p["x_TE"][1:], p["x_S"][::-1][1:-1]))
    y = np.concatenate((p["y_LE"][::-1], p["y_P"][1:], p["y_TE"][1:], p["y_S"][::-1][1:-1]))
    blade = np.column_stack((x, y))
    name = f"blade_profile_{datetime.now():%Y%m%d_%H%M%S}.txt"
    np.savetxt(name, blade, fmt="%.6f")
    
    ax["airfoil"].set_title(f"Profile saved to {name}")
    fig.canvas.draw_idle()

def load_inputs(event=None):
    name = file_box.text.strip()
    if not name.endswith(".json"):
        name += ".json"
    try:
        with open(name) as f:
            design = json.load(f)
    except FileNotFoundError:
        ax["airfoil"].set_title(f"File not found: {name}")
        fig.canvas.draw_idle()
        return

    for k, box in text_boxes.items():
        box.eventson = False
        box.set_val(str(design["Inputs"][k]))
        box.eventson = True

    for pname, (x, y) in design["Points"].items():
        if pname in pts:
            pts[pname] = [x, y]
            markers[pname].set_data([x], [y])
            labels[pname].xy = (x, y)
            sync_point_boxes(pname)

    update()
    ax["airfoil"].set_title(f"Loaded {name}")
    fig.canvas.draw_idle()

def rescale(event):
    ax["airfoil"].relim()
    ax["airfoil"].autoscale_view()
    fig.canvas.draw_idle()

def invert_y(event):
    ax["airfoil"].invert_yaxis()
    fig.canvas.draw_idle()
    

inputs = {"B1": ("Inlet angle [deg]    ", B1),
          "B2": ("Exit angle [deg]    ", B2),
          "Bg": ("Gauging angle [deg]    ", Bg),
          "s": ("Pitch [mm]    ", s),
          "c": ("Chord [mm]    ", c),
          "gamma": ("Stagger angle [deg]    ", gamma),
          "R1": ("LE radius [mm]    ", R1),
          "dB1": ("LE wedge [deg]   ", dB1),
          "R2": ("TE radius [mm]    ", R2),
          "dB2": ("TE wedge [deg]   ", dB2)}

top, h, gap = 0.9, 0.04, 0.015
text_boxes = {}
for n, (arg, (label, val)) in enumerate(inputs.items()):
    bottom = top - n * (h + gap)
    text_boxes[arg] = TextBox(fig.add_axes([0.1, bottom, 0.04, h]), label, initial=str(val))
    text_boxes[arg].on_submit(update)

point_boxes = {}
row_top = bottom - 2 * (h + gap)
# fig.text(0.12, row_top + h + 0.01, "x", ha="center")
# fig.text(0.17, row_top + h + 0.01, "y", ha="center")

for n, (name, (x, y)) in enumerate(pts.items()):
    b = row_top - n * (h + gap)
    box_x = TextBox(fig.add_axes([0.10, b, 0.04, h]), name + "    ", initial=f"{x:.4f}")
    box_y = TextBox(fig.add_axes([0.15, b, 0.04, h]), "", initial=f"{y:.4f}")
    box_x.on_submit(lambda text, name=name: set_point(name, 0, text))
    box_y.on_submit(lambda text, name=name: set_point(name, 1, text))
    point_boxes[name] = (box_x, box_y)

save_button = Button(fig.add_axes([0.05, 0.05, 0.04, 0.04]), "Save")
save_button.on_clicked(save_inputs)

profile_button = Button(fig.add_axes([0.1, 0.05, 0.04, 0.04]), "Profile")
profile_button.on_clicked(save_profile)

load_button = Button(fig.add_axes([0.15, 0.05, 0.04, 0.04]), "Load")
load_button.on_clicked(load_inputs)

file_box = TextBox(fig.add_axes([0.05, 0.10, 0.14, 0.04]), "File    ", initial="")
file_box.on_submit(load_inputs)

rescale_button = Button(fig.add_axes([0.175, 0.9, 0.04, 0.04]), "Rescale")
rescale_button.on_clicked(rescale)

invert_button = Button(fig.add_axes([0.175, 0.845, 0.04, 0.04]), "Invert")
invert_button.on_clicked(invert_y)

info = fig.text(0.02, 0.30, "", fontsize=10, va="top")

fig.canvas.mpl_connect("button_press_event", on_press)
fig.canvas.mpl_connect("motion_notify_event", on_move)
fig.canvas.mpl_connect("button_release_event", on_release)

update()
plt.show()