# CFD plots from ADS LEO
# Andrew Nery

import numpy as np
import matplotlib.pyplot as plt
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

rotor = np.loadtxt("ROTOR_FINEST.LOAD", skiprows=67)
stator = np.loadtxt("STATOR_FINEST.LOAD", skiprows=67)
rotor_fine = np.loadtxt("ROTOR_FINE.LOAD", skiprows=67)
stator_fine = np.loadtxt("STATOR_FINE.LOAD", skiprows=67)

xr = (rotor[:, 0] - rotor[:, 0].min()) / (rotor[:, 0].max() - rotor[:, 0].min())
xs = (stator[:, 0] - stator[:, 0].min()) / (stator[:, 0].max() - stator[:, 0].min())

fig1, ax1 = plt.subplots(1, 2, figsize=(12, 5))
ax1[0].plot(xs, stator[:, 7])
ax1[0].set_title("Stator")
ax1[0].set_xlabel("x/bx")
ax1[0].set_ylabel("Isentropic Mach")
ax1[0].grid(True)
ax1[1].plot(xr, rotor[:, 7], color="tab:orange")
ax1[1].set_title("Rotor")
ax1[1].set_xlabel("x/bx")
ax1[1].set_ylabel("Isentropic Mach")
ax1[1].grid(True)
fig1.tight_layout()
fig1.savefig("mach_isen.png", dpi=150)

fig2, ax2 = plt.subplots(1, 2, figsize=(12, 5))
ax2[0].plot(xs, stator[:, 13])
ax2[0].set_title("Stator")
ax2[0].set_xlabel("x/bx")
ax2[0].set_ylabel("y+")
ax2[0].grid(True)
ax2[1].plot(xr, rotor[:, 13], color="tab:orange")
ax2[1].set_title("Rotor")
ax2[1].set_xlabel("x/bx")
ax2[1].set_ylabel("y+")
ax2[1].grid(True)
fig2.tight_layout()
fig2.savefig("yplus.png", dpi=150)

print("ROTOR fine mesh average y+ =", round(rotor_fine[:, 13].mean(), 4))
print("ROTOR finest mesh average y+ =", round(rotor[:, 13].mean(), 4))
print("Difference = ", round(100 * (rotor_fine[:, 13].mean() - rotor[:, 13].mean()) / rotor[:, 13].mean(), 3), "%\n")

print("STATOR fine mesh average y+ =", round(stator_fine[:, 13].mean(), 4))
print("STATOR finest mesh average y+ =", round(stator[:, 13].mean(), 4))
print("Difference = ", round(100 * (stator_fine[:, 13].mean() - stator[:, 13].mean()) / stator[:, 13].mean(), 3), "%")

for name, x, data in (("STATOR", xs, stator), ("ROTOR", xr, rotor)):
    p = data[:, 4]
    dx = np.roll(x, -1) - x
    pm = 0.5 * (p + np.roll(p, -1))
    xm = 0.5 * (x + np.roll(x, -1))
    F = np.sum(pm * dx)
    centroid = np.sum(pm * xm * dx) / F
    front = np.sum((pm * dx)[xm <= 0.5]) / F
    print(f"\n{name} loading centroid = {centroid:.3f} x/bx")
    print(f"{name} front-half loading share = {100 * front:.1f} %")

plt.show()