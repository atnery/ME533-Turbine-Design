import numpy as np
import matplotlib.pyplot as plt

def centroid(data):
    x = data[:,0]
    y = data[:,1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x*y1 - x1*y
    A  = cross.sum() / 2
    cx = ((x + x1) * cross).sum() / (6*A)
    cy = ((y + y1) * cross).sum() / (6*A)

    return cx, cy


rm = np.loadtxt("rotor.txt")
rh = np.loadtxt("rotor_hub.txt")
rt = np.loadtxt("rotor_tip.txt")

sm = np.loadtxt("stator.txt")
sh = np.loadtxt("stator_hub.txt")
st = np.loadtxt("stator_tip.txt")

cx_rm, cy_rm = centroid(rm)
cx_rh, cy_rh = centroid(rh)
cx_rt, cy_rt = centroid(rt)

cx_sm, cy_sm = centroid(sm)
cx_sh, cy_sh = centroid(sh)
cx_st, cy_st = centroid(st)

rm[:,0] -= cx_rm
rm[:,1] -= cy_rm
rh[:,0] -= cx_rh
rh[:,1] -= cy_rh
rt[:,0] -= cx_rt
rt[:,1] -= cy_rt

sm[:,0] -= cx_sm
sm[:,1] -= cy_sm
sh[:,0] -= cx_sh
sh[:,1] -= cy_sh
st[:,0] -= cx_st
st[:,1] -= cy_st

fig, ax = plt.subplots()
ax.plot(rm[:,0], rm[:,1], label="Rotor Mid")
ax.plot(rh[:,0], rh[:,1], label="Rotor Hub")
ax.plot(rt[:,0], rt[:,1], label="Rotor Tip")
ax.set_aspect("equal")
ax.grid()
ax.set_title("Rotor Sections")
ax.set_xlabel("Axial coordinate [in]")
ax.set_ylabel("Tangential coordinate [in]")
ax.legend()

fig, ax = plt.subplots()
ax.plot(sm[:,0], sm[:,1], label="Stator Mid")
ax.plot(sh[:,0], sh[:,1], label="Stator Hub")
ax.plot(st[:,0], st[:,1], label="Stator Tip")
ax.set_aspect("equal")
ax.grid()
ax.invert_yaxis()
ax.set_title("Stator Sections")
ax.set_xlabel("Axial coordinate [in]")
ax.set_ylabel("Tangential coordinate [in]")
ax.legend()

plt.show()
