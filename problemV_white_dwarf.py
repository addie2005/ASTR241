import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

# cgs constants
G = 6.67430e-8
c = 2.99792458e10
h = 6.62607015e-27
m_e = 9.1093837015e-28
m_H = 1.6735575e-24
M_sun = 1.98847e33

# helium-carbon-oxygen white dwarfs: Z/A = 0.5, so A/Z = 2
A_over_Z = 2.0

a = np.pi * m_e**4 * c**5 / (3.0 * h**3)
b = (8.0 * np.pi * m_H / 3.0) * A_over_Z * (m_e * c / h)**3
r0 = np.sqrt(2.0 * a / (np.pi * G * b**2))
M0 = 4.0 * np.pi * b * r0**3

print(f"r0 = {r0:.6e} cm")
print(f"M0 = {M0 / M_sun:.6f} M_sun")


def wd_rhs(eta, y):
    x, q = y

    # keep x from ever hitting zero inside the solver
    if x <= 0.0:
        x = 1e-300

    sqrt_term = np.sqrt(1.0 + x**2)
    dx_deta = -(q / eta**2) * (sqrt_term / x)
    dq_deta = eta**2 * x**3
    return [dx_deta, dq_deta]


def q_zero(eta, y):
    return y[1]


q_zero.terminal = True
q_zero.direction = -1


def integrate_inward(q_surface, eta_surface, x_start=1e-6, eta_min=1e-6,
                     rtol=1e-7, atol=1e-9):
    # start a tiny distance inside the surface instead of at x = 0 exactly
    # near the surface, x^2 ~ 2 q_R (eta_R - eta) / eta_R^2
    delta_eta = eta_surface**2 * x_start**2 / (2.0 * q_surface)
    eta_start = eta_surface - delta_eta

    if eta_start <= eta_min:
        raise ValueError("eta_start <= eta_min; decrease x_start or eta_min.")

    y0 = [x_start, q_surface]

    sol = solve_ivp(
        wd_rhs,
        (eta_start, eta_min),
        y0,
        method='RK45',
        events=q_zero,
        rtol=rtol,
        atol=atol,
        max_step=0.05
    )
    return sol


def center_mass_residual(eta_surface, q_surface, eta_min=1e-6):
    sol = integrate_inward(q_surface, eta_surface, eta_min=eta_min)

    # if q reaches zero before the center, the guessed radius is too large
    if len(sol.t_events[0]) > 0:
        return -1.0

    # otherwise use the mass left in the innermost zone
    return sol.y[1, -1] / q_surface


def find_eta_surface(q_surface, eta_lo=1e-3, eta_hi=30.0, eta_min=1e-6):
    eta_grid = np.geomspace(eta_lo, eta_hi, 80)
    values = []

    for eta_surface in eta_grid:
        try:
            residual = center_mass_residual(eta_surface, q_surface, eta_min=eta_min)
            values.append((eta_surface, residual))
        except Exception:
            pass

    for (eta1, f1), (eta2, f2) in zip(values[:-1], values[1:]):
        if np.sign(f1) != np.sign(f2):
            root = root_scalar(
                lambda eta: center_mass_residual(eta, q_surface, eta_min=eta_min),
                bracket=[eta1, eta2],
                method='brentq',
                xtol=1e-10,
                rtol=1e-10,
                maxiter=200
            )
            return root.root

    raise RuntimeError(f"Could not bracket eta_R for q_R = {q_surface:.6e}")


def solve_white_dwarf_for_mass(M_target_Msun, eta_min=1e-6):
    q_surface = (M_target_Msun * M_sun) / M0
    eta_surface = find_eta_surface(q_surface, eta_min=eta_min)
    sol = integrate_inward(q_surface, eta_surface, eta_min=eta_min)

    radius_cm = r0 * eta_surface

    return {
        'M_Msun': M_target_Msun,
        'q_surface': q_surface,
        'eta_surface': eta_surface,
        'R_cm': radius_cm,
        'R_1e9cm': radius_cm / 1e9,
        'eta': sol.t,
        'x': sol.y[0],
        'q': sol.y[1],
    }


# mass grid for the model curve
mass_grid = np.concatenate([
    np.geomspace(0.001, 0.02, 12, endpoint=False),
    np.linspace(0.02, 1.30, 45, endpoint=False),
    np.linspace(1.30, 1.439, 35)
])

solutions = []
for M in mass_grid:
    print(f"Solving M = {M:.5f} M_sun")
    solutions.append(solve_white_dwarf_for_mass(M))

model_masses = np.array([s['M_Msun'] for s in solutions])
model_radii = np.array([s['R_1e9cm'] for s in solutions])

# save the model results too
model_table = pd.DataFrame({
    'M_Msun': model_masses,
    'R_cm': np.array([s['R_cm'] for s in solutions]),
    'R_1e9cm': model_radii,
    'eta_surface': np.array([s['eta_surface'] for s in solutions]),
    'q_surface': np.array([s['q_surface'] for s in solutions]),
})
model_table.to_csv('problemV_model_results.csv', index=False)

# load the comparison data from the homework file
wd_data = pd.read_csv('ps_09_2024_WDdata.csv')
obs_M = wd_data['M in M_S'].to_numpy()
obs_dM_plus = wd_data['dM+'].to_numpy()
obs_dM_minus = wd_data['dM-'].to_numpy()
obs_R = wd_data['R in 10^9 cm'].to_numpy()
obs_dR_plus = wd_data['dR+'].to_numpy()
obs_dR_minus = wd_data['dR-'].to_numpy()

# mass-radius plot
plt.figure(figsize=(7.2, 5.2))
plt.plot(model_masses, model_radii, label='Model (He/C/O WD)')
plt.errorbar(
    obs_M, obs_R,
    xerr=[obs_dM_minus, obs_dM_plus],
    yerr=[obs_dR_minus, obs_dR_plus],
    fmt='o', capsize=2, label='Binary WD data'
)
plt.xlabel(r'$M/M_\odot$')
plt.ylabel(r'$R\ (10^9\ \mathrm{cm})$')
plt.title('White Dwarf Mass-Radius Relation')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig('problemV_mass_radius.png', dpi=300)
plt.show()

# example x(eta) profiles for a few masses
profile_masses = [0.2, 0.6, 1.0, 1.3]
plt.figure(figsize=(7.2, 5.2))
for M in profile_masses:
    s = solve_white_dwarf_for_mass(M)
    eta_plot = s['eta'][::-1]   # center to surface
    x_plot = s['x'][::-1]
    plt.plot(eta_plot, x_plot, label=rf'$M={M:.1f}\,M_\odot$')

plt.xlabel(r'$\eta$')
plt.ylabel(r'$x(\eta)$')
plt.title('Dimensionless Fermi Momentum Profiles')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig('problemV_x_profiles.png', dpi=300)
plt.show()

