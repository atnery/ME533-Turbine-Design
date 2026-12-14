# Airfoil section overlays
# Andrew Nery

import numpy as np
import matplotlib.pyplot as plt

def centroid(data):
    x = data[:, 0]
    y = data[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    A = cross.sum() / 2
    cx = ((x + x1) * cross).sum() / (6 * A)
    cy = ((y + y1) * cross).sum() / (6 * A)
    return cx, cy

stator = {"Hub": np.loadtxt("stator_hub.txt"),
          "Mid": np.loadtxt("stator.txt"),
          "Tip": np.loadtxt("stator_tip.txt")}
rotor = {"Hub": np.loadtxt("rotor_hub.txt"),
         "Mid": np.loadtxt("rotor.txt"),
         "Tip": np.loadtxt("rotor_tip.txt")}

for sections in (stator, rotor):
    for data in sections.values():
        cx, cy = centroid(data)
        data[:, 0] -= cx
        data[:, 1] -= cy

fig, ax = plt.subplots(1, 2, figsize=(12, 6))

for name, data in stator.items():
    closed = np.vstack([data, data[:1]])
    ax[0].plot(closed[:, 0], closed[:, 1], label="Stator " + name)
ax[0].invert_yaxis()
ax[0].set_title("Stator Sections")

for name, data in rotor.items():
    closed = np.vstack([data, data[:1]])
    ax[1].plot(closed[:, 0], closed[:, 1], label="Rotor " + name)    
ax[1].set_title("Rotor Sections")

for a in ax:
    a.set_aspect("equal")
    a.grid()
    a.set_xlabel("Axial coordinate [mm]")
    a.set_ylabel("Tangential coordinate [mm]")
    a.legend()

fig.tight_layout()
fig.savefig("airfoil_sections.png", dpi=300, bbox_inches="tight")
plt.show()