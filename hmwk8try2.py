import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

M = 1e31
G = 6.674e-11
m = 1e26
R = 1.7e10
P = 5.6e4
v = 0
dt = 1e4
gamma = 5/3

ts = [0]
vs = [v]
Rs = [R]
Ps = [P]

for i in range(150):
    R_old = R

    v = v + (((4*np.pi*R**2*P)/m) - (G*M/R**2)) * dt
    R = R + v*dt
    P = P * (R_old / R)**(3*gamma)

    ts.append((i + 1) * dt)
    vs.append(v)
    Rs.append(R)
    Ps.append(P)

def make_plot(x, y, title, ylabel):
    plt.figure(figsize=(8,5))
    plt.plot(x, y)
    plt.title(title)
    plt.xlabel('t (s)')
    plt.ylabel(ylabel)
    plt.grid()
    plt.tight_layout()
    plt.show()

make_plot(ts, vs, 'Radial Velocity vs Time', 'v (m/s)')
make_plot(ts, Rs, 'Radius vs Time', 'R (m)')
make_plot(ts, Ps, 'Pressure vs Time', 'P (N/m^2)')


# period from successive maxima in v(t)
v_peaks, _ = find_peaks(vs)
v_peak_times = [ts[i] for i in v_peaks]
periods = np.diff(v_peak_times)

Pi_sec = np.mean(periods)
Pi_days = Pi_sec / 86400

print("Velocity peak times (s):", v_peak_times)
print("Periods between peaks (s):", periods)
print("Average period (s):", Pi_sec)
print("Average period (days):", Pi_days)

# equilibrium radius from midpoint between R maxima and minima
R_max_idx, _ = find_peaks(Rs)
R_min_idx, _ = find_peaks([-r for r in Rs])

R_max = np.mean([Rs[i] for i in R_max_idx])
R_min = np.mean([Rs[i] for i in R_min_idx])
R_eq = 0.5 * (R_max + R_min)

print("Average R_max (m):", R_max)
print("Average R_min (m):", R_min)
print("Equilibrium radius R0 (m):", R_eq)

# period from Eq. (14.14)
rho0 = 3 * M / (4 * np.pi * R_eq**3)

Pi_eq_sec = 2 * np.pi / np.sqrt((4/3) * np.pi * G * rho0 * (3*gamma - 4))
Pi_eq_days = Pi_eq_sec / 86400

print("rho0 (kg/m^3):", rho0)
print("Eq. 14.14 period (s):", Pi_eq_sec)
print("Eq. 14.14 period (days):", Pi_eq_days)