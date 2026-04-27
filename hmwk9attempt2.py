import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# constants
G     = 6.67430e-8
c     = 2.99792458e10
h     = 6.62607015e-27
m_e   = 9.1093837015e-28
m_H   = 1.6735575e-24
M_sun = 1.98847e33

A_over_Z = 2.0   # He/C/O white dwarf: Z/A = 0.5, so A/Z = 2

# Problem U normalization constants
a  = np.pi * m_e**4 * c**5 / (3.0 * h**3)
b  = (8.0 * np.pi * m_H / 3.0) * A_over_Z * (m_e * c / h)**3
r0 = np.sqrt(2.0 * a / (np.pi * G * b**2))
M0 = 4.0 * np.pi * b * r0**3
M0_solar = M0 / M_sun

print(f"r0       = {r0:.6e} cm")
print(f"M0       = {M0_solar:.6f} M_sun")
print(f"q_Ch     ≈ {1.44/M0_solar:.4f}  (q at Chandrasekhar mass)")
print(f"q_max will be set to 5.0 > q_Ch\n")


# ODE right-hand side
def rhs(q, y):
    x, eta = y
    if x   <= 0: x   = 1e-30
    if eta <= 0: eta = 1e-30
    dx_dq   = -(q * np.sqrt(1.0 + x**2)) / (eta**4 * x**4)
    deta_dq =  1.0 / (eta**2 * x**3)
    return [dx_dq, deta_dq]


# Surface event
X_SURF = 0.05

def hit_surface(q, y):
    return y[0] - X_SURF

hit_surface.terminal  = True
hit_surface.direction = -1   # only fire while x is decreasing


# Near-center series expansion for initial conditions
def center_ic(xc, q0):
    A    = (3.0 / xc**3) ** (1.0 / 3.0)
    C    = np.sqrt(1.0 + xc**2) / (A**4 * xc**4)
    eta0 = A * q0 ** (1.0 / 3.0)
    x0   = xc - 1.5 * C * q0 ** (2.0 / 3.0)
    return x0, eta0


# Integrate star
def integrate_star(xc, q0=1e-4, q_max=5.0):
    """
    xc:    central degeneracy parameter (free parameter swept over)
    q0:    starting mass coordinate (small but avoids q=0 singularity)
    q_max: must exceed q_Ch ≈ 2.03 for He/C/O white dwarfs
    """
    x0, eta0 = center_ic(xc, q0)
    if x0 <= X_SURF:
        return None   # xc is too small for this q0

    sol = solve_ivp(
        rhs,
        (q0, q_max),
        [x0, eta0],
        method='Radau',     # implicit stiff solver; essential near x --> 0
        events=hit_surface,
        rtol=1e-10,
        atol=1e-12,
    )

    if len(sol.t_events[0]) == 0:
        # Surface never reached within q_max--> approaching Chandrasekhar limit
        return None

    q_R   = sol.t_events[0][0]
    eta_R = sol.y_events[0][0][1]

    return {
        'xc'      : xc,
        'M_solar' : q_R * M0_solar,
        'R_1e9cm' : r0 * eta_R / 1e9,
    }


# Sweep x_c
xc_grid = np.concatenate([
    np.geomspace(0.20,    5.0,  20, endpoint=False),
    np.geomspace(5.0,   50.0,  20, endpoint=False),
    np.geomspace(50.0, 3000.0, 30),
])

results = []
for xc in xc_grid:
    r = integrate_star(xc)
    if r is not None:
        results.append(r)
        print(f"xc = {xc:9.3f}  |  M = {r['M_solar']:.6f} M_sun"
              f"  |  R = {r['R_1e9cm']:.4f} x10^9 cm")
    else:
        print(f"xc = {xc:9.3f}  |  (approaching Chandrasekhar limit)")

if not results:
    raise RuntimeError("No models converged – check constants or q_max.")

xc_arr = np.array([r['xc']       for r in results])
M_arr  = np.array([r['M_solar']  for r in results])
R_arr  = np.array([r['R_1e9cm']  for r in results])

M_ch  = np.max(M_arr)
xc_ch = xc_arr[np.argmax(M_arr)]

print()
print("=" * 55)
print(f"  Chandrasekhar mass  =  {M_ch:.4f}  M_sun")
print(f"  (best estimate at x_c = {xc_ch:.1f})")
print("=" * 55)


#Plots
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.plot(xc_arr, M_arr, 'o-', ms=4, lw=1.5)
ax.axhline(M_ch, color='r', ls='--',
           label=f"$M_{{Ch}}$ = {M_ch:.4f} $M_\\odot$")
ax.set_xscale('log')
ax.set_xlabel(r'Central degeneracy parameter $x_c$', fontsize=12)
ax.set_ylabel(r'$M\,/\,M_\odot$', fontsize=12)
ax.set_title('Problem W: Convergence to Chandrasekhar Mass', fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.4)

ax = axes[1]
ax.plot(M_arr, R_arr, 'o-', ms=4, lw=1.5, color='steelblue')
ax.set_xlabel(r'$M\,/\,M_\odot$', fontsize=12)
ax.set_ylabel(r'$R\;(10^9\;\mathrm{cm})$', fontsize=12)
ax.set_title('Problem W: Mass-Radius Relation', fontsize=12)
ax.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig('problemW_standalone.png', dpi=150)
plt.show()

print("\nPlot saved to problemW_standalone.png")