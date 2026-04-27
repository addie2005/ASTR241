import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Physical constants (CGS)
G = 6.67430e-8
c = 2.99792458e10
h = 6.62607015e-27
m_e = 9.1093837015e-28
m_H = 1.6735575e-24
M_sun = 1.98847e33

# He/C/O white dwarfs: Z/A = 0.5  ->  A/Z = 2
A_over_Z = 2.0

# EOS constants from Problem U
a = np.pi * m_e**4 * c**5 / (3.0 * h**3)
b = (8.0 * np.pi * m_H / 3.0) * A_over_Z * (m_e * c / h)**3

# Problem W scaling (this is the normalization implied by the given equations)
r0 = np.sqrt(a / (G * b**2))
M0_cgs = b * r0**3
M0_solar = M0_cgs / M_sun

print(f"r0 = {r0:.6e} cm")
print(f"M0 = {M0_solar:.6f} M_sun")


# Equivalent eta-form ODE system
def rhs_eta(eta, y):
    """
    y[0] = x(eta)
    y[1] = theta(eta)
    """
    x, theta = y

    # Numerical safety
    x = max(x, 1e-14)
    eta = max(eta, 1e-14)

    dx_deta = -(theta / (8.0 * eta**2)) * (np.sqrt(1.0 + x**2) / x)
    dtheta_deta = 4.0 * np.pi * eta**2 * x**3

    return [dx_deta, dtheta_deta]


# Surface event
def hit_surface(eta, y):
    x, theta = y
    return x - 1e-6

hit_surface.terminal = True
hit_surface.direction = -1


# Center start from series expansion
def center_start(xc, eta0=1e-6):
    """
    Near the center:
        theta ~ (4*pi/3) * xc^3 * eta^3
        x     ~ xc - (pi/12) * xc^2 * sqrt(1+xc^2) * eta^2
    """
    x0 = xc - (np.pi / 12.0) * xc**2 * np.sqrt(1.0 + xc**2) * eta0**2
    theta0 = (4.0 * np.pi / 3.0) * xc**3 * eta0**3
    return eta0, [x0, theta0]


# Solve one model for chosen central degeneracy parameter xc
def solve_model(xc, eta_max=50.0, rtol=1e-8, atol=1e-10):
    eta0, y0 = center_start(xc)

    sol = solve_ivp(
        rhs_eta,
        (eta0, eta_max),
        y0,
        events=hit_surface,
        rtol=rtol,
        atol=atol,
        max_step=0.05
    )

    if len(sol.t_events[0]) == 0:
        print(f"No surface hit for xc = {xc:.5f}")
        return None

    eta_surface = sol.t_events[0][0]
    x_surface, theta_surface = sol.y_events[0][0]
    mass_solar = theta_surface * M0_solar

    return {
        "xc": xc,
        "eta_surface": eta_surface,
        "theta_surface": theta_surface,
        "mass_solar": mass_solar,
        "solution": sol
    }


# Scan over xc values
xc_grid = np.geomspace(0.5, 300.0, 30)

results = []
for xc in xc_grid:
    out = solve_model(xc)
    if out is not None:
        results.append(out)
        print(f"xc = {xc:10.5f}   M = {out['mass_solar']:.8f} M_sun   eta_R = {out['eta_surface']:.6f}")

if len(results) == 0:
    raise RuntimeError("No successful models were found.")

xc_vals = np.array([r["xc"] for r in results])
masses = np.array([r["mass_solar"] for r in results])
eta_vals = np.array([r["eta_surface"] for r in results])

imax = np.argmax(masses)
M_ch = masses[imax]
xc_best = xc_vals[imax]

print("\nProblem W results:")
print(f"Estimated Chandrasekhar mass = {M_ch:.8f} M_sun")
print(f"At central degeneracy parameter xc = {xc_best:.6f}")

# Save convergence table
table = np.column_stack([xc_vals, masses, eta_vals])
np.savetxt(
    "problemW_convergence.csv",
    table,
    delimiter=",",
    header="xc,mass_Msun,eta_surface",
    comments=""
)

# Plot convergence
plt.figure(figsize=(7, 4.8))
plt.plot(xc_vals, masses, marker='o')
plt.xscale('log')
plt.xlabel(r"$x_c$")
plt.ylabel(r"$M/M_\odot$")
plt.title("Problem W: Convergence to the Chandrasekhar Mass")
plt.grid(True)
plt.tight_layout()
plt.show()