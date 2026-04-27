import numpy as np
import matplotlib.pyplot as plt
from fractions import Fraction


class Polytrope:

    def __init__(self, n):
        self.n = n
        self.xi_vals = None
        self.q_vals = None   # q[0] = D, q[1] = xi^2 dD/dxi

    def _LaneEmden(self, xi, q):
        f = np.zeros_like(q)
        eps = 1e-8

        if xi < eps:
            f[0] = 3.0 * q[1]
        else:
            f[0] = q[1] / xi ** 2

        f[1] = -xi ** 2 * max(q[0], 0.0) ** self.n
        return f

    def _rk4_step(self, xi, q, h):
        k1 = self._LaneEmden(xi, q)
        k2 = self._LaneEmden(xi + 0.5 * h, q + 0.5 * h * k1)
        k3 = self._LaneEmden(xi + 0.5 * h, q + 0.5 * h * k2)
        k4 = self._LaneEmden(xi + h, q + h * k3)
        return q + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def _initial_conditions(self, xi0=1e-6):
        D0 = 1.0 - xi0 ** 2 / 6.0 + self.n * xi0 ** 4 / 120.0
        dD0 = -xi0 / 3.0 + self.n * xi0 ** 3 / 30.0
        q0 = np.array([D0, xi0 ** 2 * dD0], dtype=np.float64)
        return xi0, q0

    def solve(self, xi_max=50.0, h=0.001):
        xi, q = self._initial_conditions()

        xi_vals = [xi]
        q_vals = [q.copy()]

        while xi < xi_max and q[0] > 0.0:
            q = self._rk4_step(xi, q, h)
            xi += h
            xi_vals.append(xi)
            q_vals.append(q.copy())

        self.xi_vals = np.array(xi_vals)
        self.q_vals = np.array(q_vals)
        return self.xi_vals, self.q_vals

    def surface_properties(self):
        xi_vals, q_vals = self.xi_vals, self.q_vals

        for i in range(1, len(xi_vals)):
            if q_vals[i, 0] < 0:
                x1, x2 = xi_vals[i - 1], xi_vals[i]
                y1, y2 = q_vals[i - 1, 0], q_vals[i, 0]

                xi1 = x1 - y1 * (x2 - x1) / (y2 - y1)

                q1_interp = q_vals[i - 1, 1] + (q_vals[i, 1] - q_vals[i - 1, 1]) * (xi1 - x1) / (x2 - x1)

                mass_coeff = -q1_interp
                return xi1, mass_coeff

        return None, None

    def plot(self):
        if self.xi_vals is None or self.q_vals is None:
            raise RuntimeError("Run solve() first.")

        fig, ax = plt.subplots()
        ax.semilogx(self.xi_vals, self.q_vals[:, 0],
                    label='n = ' + str(Fraction(self.n).limit_denominator()))
        ax.set_xlabel(r'Dimensionless Radius, $\xi$')
        ax.set_ylabel(r'Dimensionless Density, $D_n$')
        ax.set_xlim(0.1, 200)
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False)
        return fig


def load_mesa_profile(filename):
    """
    Load the present-day solar MESA profile from Sun_MESA_present.txt.
    Returns arrays ordered from center -> surface.
    """
    with open(filename, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    # second table begins after the blank line following the global header
    zone_header_line = None
    zone_data_start = None
    for i, line in enumerate(lines):
        if "mass" in line and "radius" in line and "luminosity" in line and "pressure" in line:
            zone_header_line = i
            zone_data_start = i + 1
            break

    if zone_header_line is None:
        raise RuntimeError("Could not find zone-data header in MESA file.")

    headers = lines[zone_header_line].split()
    rows = [line.split() for line in lines[zone_data_start:] if line.strip()]

    mesa = {h: [] for h in headers}
    for row in rows:
        for h, val in zip(headers, row):
            mesa[h].append(float(val))

    for h in headers:
        mesa[h] = np.array(mesa[h], dtype=float)

    # MESA file is surface -> center; reverse so we have center -> surface
    for h in headers:
        mesa[h] = mesa[h][::-1]

    return mesa


# Problem Q

# constants in cgs
G = 6.67430e-8
k_B = 1.380649e-16
m_H = 1.6735575e-24
sigma_SB = 5.670374419e-5

M_sun = 1.98847e33
R_sun = 6.957e10
L_sun = 3.828e33

# new polytrope from problem P
n = 3
gamma = 5 / 3
mu = 0.61
X = 0.70

# load MESA present-day solar model
mesa_filename = "Sun_MESA_present.txt"
mesa = load_mesa_profile(mesa_filename)

# use the present-day solar surface CNO catalyst abundance from the MESA file
# (C + N + O mass fractions in the outermost zone)
X_CNO = mesa["c12"][-1] + mesa["n14"][-1] + mesa["o16"][-1]

print("Using X_CNO from MESA surface abundances:")
print(f"X_CNO = {X_CNO:.6e}")


# solve Lane-Emden:

p = Polytrope(n)
p.solve(h=0.001)

xi1, mass_coeff = p.surface_properties()

xi_vals = p.xi_vals
q_vals = p.q_vals

mask = xi_vals <= xi1
xi = xi_vals[mask]
D = q_vals[mask, 0]

r = (xi / xi1) * R_sun
r_over_R = r / R_sun

# central quantities and profiles for the n=3 model:

rho_c = (M_sun * xi1 ** 3) / (4 * np.pi * R_sun ** 3 * mass_coeff)
P_c = (G * M_sun ** 2 * xi1 ** 4) / (4 * np.pi * (n + 1) * R_sun ** 4 * mass_coeff ** 2)
T_c = (P_c * mu * m_H) / (rho_c * k_B)

rho = rho_c * D ** n
P = P_c * D ** (n + 1)
T = T_c * D

# convective criterion for the n=3 ideal-gas polytrope:
# P ~ D^(n+1) = D^4 and T ~ D, so (T/P)(dP/dT) = 4
C = np.full_like(r, (n + 1) - gamma / (gamma - 1))

print("\nProblem Q polytrope results:")
print(f"n = {n}")
print(f"xi1 = {xi1:.6f}")
print(f"-xi1^2 dD/dxi at xi1 = {mass_coeff:.6f}")
print(f"rho_c = {rho_c:.6e} g/cm^3")
print(f"P_c   = {P_c:.6e} dyn/cm^2")
print(f"T_c   = {T_c:.6e} K")
print(f"C(r)  = {C[0]:.6f} everywhere")


# p-p + CNO energy generation:

T6 = T / 1.0e6

# p-p chain [erg g^-1 s^-1], same form as your HW6 code
epsilon_pp = 2.41e6 * rho * X ** 2 * (T6 ** (-2 / 3)) * np.exp(-33.8 * (T6 ** (-1 / 3)))

# CNO cycle [erg g^-1 s^-1], standard T6 form in cgs
epsilon_cno = 8.67e27 * rho * X * X_CNO * (T6 ** (-2 / 3)) * np.exp(-152.28 * (T6 ** (-1 / 3)))

epsilon_total = epsilon_pp + epsilon_cno

dL_dr = 4.0 * np.pi * r ** 2 * rho * epsilon_total

L_r = np.zeros_like(r)
for i in range(1, len(r)):
    dr = r[i] - r[i - 1]
    L_r[i] = L_r[i - 1] + 0.5 * (dL_dr[i] + dL_dr[i - 1]) * dr

print("\nPolytrope luminosity results:")
print(f"L(surface) = {L_r[-1]:.6e} erg/s")
print(f"L(surface)/L_sun = {L_r[-1] / L_sun:.6e}")
print(f"central eps_pp  = {epsilon_pp[0]:.6e} erg g^-1 s^-1")
print(f"central eps_cno = {epsilon_cno[0]:.6e} erg g^-1 s^-1")
print(f"central eps_cno / eps_pp = {epsilon_cno[0] / epsilon_pp[0]:.6e}")


# MESA quantities for comparison:
r_mesa = mesa["radius"]                   # in R_sun
rho_mesa = 10.0 ** mesa["logRho"]         # g/cm^3
P_mesa = mesa["pressure"]                 # dyn/cm^2
T_mesa = 10.0 ** mesa["logT"]             # K
L_mesa = mesa["luminosity"]               # in L_sun

# actual temperature gradient in MESA is gradT = dlnT/dlnP
# so dlnP/dlnT = 1/gradT
C_mesa = 1.0 / mesa["gradT"] - gamma / (gamma - 1)

# numerical derivative of luminosity profile
dL_dr_mesa = np.gradient(L_mesa * L_sun, r_mesa * R_sun)

print("\nMESA present-day Sun reference values:")
print(f"MESA central rho = {rho_mesa[0]:.6e} g/cm^3")
print(f"MESA central P   = {P_mesa[0]:.6e} dyn/cm^2")
print(f"MESA central T   = {T_mesa[0]:.6e} K")
print(f"MESA surface L/L_sun = {L_mesa[-1]:.6e}")

# plots: structure comparison

fig, axs = plt.subplots(2, 2, figsize=(12, 9))

axs[0, 0].plot(r_over_R, rho, label="n = 3 polytrope")
axs[0, 0].plot(r_mesa, rho_mesa, label="MESA Sun")
axs[0, 0].set_xlabel(r"$r/R_\odot$")
axs[0, 0].set_ylabel(r"$\rho(r)$ [g cm$^{-3}$]")
axs[0, 0].set_title("Density Profile")
axs[0, 0].legend(frameon=False)

axs[0, 1].plot(r_over_R, P, label="n = 3 polytrope")
axs[0, 1].plot(r_mesa, P_mesa, label="MESA Sun")
axs[0, 1].set_xlabel(r"$r/R_\odot$")
axs[0, 1].set_ylabel(r"$P(r)$ [dyn cm$^{-2}$]")
axs[0, 1].set_title("Pressure Profile")
axs[0, 1].legend(frameon=False)

axs[1, 0].plot(r_over_R, T, label="n = 3 polytrope")
axs[1, 0].plot(r_mesa, T_mesa, label="MESA Sun")
axs[1, 0].set_xlabel(r"$r/R_\odot$")
axs[1, 0].set_ylabel(r"$T(r)$ [K]")
axs[1, 0].set_title("Temperature Profile")
axs[1, 0].legend(frameon=False)

axs[1, 1].plot(r_over_R, C, label="n = 3 polytrope")
axs[1, 1].plot(r_mesa, C_mesa, label="MESA Sun")
axs[1, 1].axhline(0.0, linestyle="--")
axs[1, 1].set_xlabel(r"$r/R_\odot$")
axs[1, 1].set_ylabel(r"$C(r)$")
axs[1, 1].set_title("Convective Instability Criterion")
axs[1, 1].legend(frameon=False)

plt.tight_layout()
plt.show()


# plots: luminosity comparison

fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))

axs[0].plot(r_over_R, dL_dr, label="n = 3 polytrope")
axs[0].plot(r_mesa, dL_dr_mesa, label="MESA Sun")
axs[0].set_xlabel(r"$r/R_\odot$")
axs[0].set_ylabel(r"$dL/dr$ [erg s$^{-1}$ cm$^{-1}$]")
axs[0].set_title("Luminosity Gradient")
axs[0].legend(frameon=False)

axs[1].plot(r_over_R, L_r / L_sun, label="n = 3 polytrope")
axs[1].plot(r_mesa, L_mesa, label="MESA Sun")
axs[1].set_xlabel(r"$r/R_\odot$")
axs[1].set_ylabel(r"$L(r)/L_\odot$")
axs[1].set_title("Luminosity Generated Within Radius $r$")
axs[1].legend(frameon=False)

plt.tight_layout()
plt.show()