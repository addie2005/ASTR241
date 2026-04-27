import numpy as np
import matplotlib.pyplot as plt
from fractions import Fraction


class Polytrope:

    def __init__(self, n):
        self.n = n

        self.xi_vals = None  # store solver output, xi values

        # q is the two first order equations:
        self.q_vals = None  # store solver output, q[0] = delta0, q[1]= delta1

    def _LaneEmden(self, xi, q):  # set up Lane–Emden math
        f = np.zeros_like(q)  # f is the vector of derivatives, this goes into the solver later
        eps = 1e-8  # epsilon, very tiny but not zero, to avoid explosions

        if xi < eps:
            f[0] = 3.0 * q[1]  # series expansion to avoid division by zero
        else:
            f[0] = q[1] / xi ** 2  # delta0 prime

        f[1] = -xi ** 2 * max(q[0], 0.0) ** self.n  # delta1 prime, clamp q[0] (delta0 prime) to avoid NaNs
        return f

    def _rk4_step(self, xi, q, h):  # set up the Runge-Kutta math, plug in the Lane-Emden math
        k1 = self._LaneEmden(xi, q)
        k2 = self._LaneEmden(xi + 0.5 * h, q + 0.5 * h * k1)
        k3 = self._LaneEmden(xi + 0.5 * h, q + 0.5 * h * k2)
        k4 = self._LaneEmden(xi + h, q + h * k3)
        return q + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def _initial_conditions(self, xi0=1e-6):  # small non-zero xi0 to avoid explosion
        D0 = 1.0 - xi0 ** 2 / 6.0 + self.n * xi0 ** 4 / 120.0
        dD0 = -xi0 / 3.0 + self.n * xi0 ** 3 / 30.0
        q0 = np.array([D0, xi0 ** 2 * dD0], dtype=np.float64)
        return xi0, q0

    def solve(self, xi_max=50.0, h=0.001):  # solver makes it all go and stores results
        xi, q = self._initial_conditions()

        xi_vals = [xi]
        q_vals = [q.copy()]

        while xi < xi_max and q[0] > 0.0:  # stop only after D crosses zero
            q = self._rk4_step(xi, q, h)
            xi += h
            xi_vals.append(xi)
            q_vals.append(q.copy())

        self.xi_vals = np.array(xi_vals)
        self.q_vals = np.array(q_vals)
        return self.xi_vals, self.q_vals

    def surface_properties(self):  # interpolate surface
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

    def plot(self):  # plot stored solution
        if self.xi_vals is None or self.q_vals is None:
            raise RuntimeError("Hey! Run solve() first!")

        fig, ax = plt.subplots()
        ax.semilogx(self.xi_vals, self.q_vals[:, 0],
                    label='n = ' + str(Fraction(self.n).limit_denominator()))
        ax.set_xlabel(r'Dimensionless Radius, $\xi$')
        ax.set_ylabel(r'Dimensionless Density, $D_n$')
        ax.set_xlim(0.1, 200)
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False)
        return fig

# =================================================
# Homework 6 Add-Ons
# =================================================

# constants in cgs
G   = 6.67430e-8          # cm^3 g^-1 s^-2
k_B = 1.380649e-16        # erg K^-1
m_H = 1.6735575e-24       # g

M_sun = 1.98847e33        # g
R_sun = 6.957e10          # cm
L_sun = 3.828e33          # erg/s

# problem parameters
n = 3/2
gamma = 5/3
mu = 0.61
X = 0.70


p = Polytrope(n)
p.solve(h=0.001)

xi1, mass_coeff = p.surface_properties()

xi_vals = p.xi_vals
q_vals = p.q_vals

# keep only interior points up to the surface
mask = xi_vals <= xi1
xi = xi_vals[mask]
D = q_vals[mask, 0]

# physical radius
r = (xi / xi1) * R_sun
r_over_R = r / R_sun


# Problem M

# central quantities
rho_c = (M_sun * xi1**3) / (4 * np.pi * R_sun**3 * mass_coeff)
P_c   = (G * M_sun**2 * xi1**4) / (4 * np.pi * (n + 1) * R_sun**4 * mass_coeff**2)
T_c   = (P_c * mu * m_H) / (rho_c * k_B)

# profiles
rho = rho_c * D**n
P   = P_c * D**(n + 1)
T   = T_c * D

# convective instability criterion
# for this polytrope, (T/P)(dP/dT) = n + 1 exactly
C = np.full_like(r, (n + 1) - gamma / (gamma - 1))

print("Problem M results:")
print(f"n = {n}")
print(f"xi1 = {xi1:.6f}")
print(f"-xi1^2 dD/dxi at xi1 = {mass_coeff:.6f}")
print(f"rho_c = {rho_c:.6e} g/cm^3")
print(f"P_c   = {P_c:.6e} dyn/cm^2")
print(f"T_c   = {T_c:.6e} K")

fig, axs = plt.subplots(2, 2, figsize=(12, 9))

axs[0, 0].plot(r_over_R, rho)
axs[0, 0].set_xlabel(r"$r/R_\odot$")
axs[0, 0].set_ylabel(r"$\rho(r)$ [g cm$^{-3}$]")
axs[0, 0].set_title("Density Profile")

axs[0, 1].plot(r_over_R, P)
axs[0, 1].set_xlabel(r"$r/R_\odot$")
axs[0, 1].set_ylabel(r"$P(r)$ [dyn cm$^{-2}$]")
axs[0, 1].set_title("Pressure Profile")

axs[1, 0].plot(r_over_R, T)
axs[1, 0].set_xlabel(r"$r/R_\odot$")
axs[1, 0].set_ylabel(r"$T(r)$ [K]")
axs[1, 0].set_title("Temperature Profile")

axs[1, 1].plot(r_over_R, C)
axs[1, 1].axhline(0.0, linestyle='--')
axs[1, 1].set_xlabel(r"$r/R_\odot$")
axs[1, 1].set_ylabel(r"$C(r)$")
axs[1, 1].set_title("Convective Instability Criterion")
axs[1, 1].set_ylim(-0.01, 0.01)

plt.tight_layout()
plt.show()


# Problem N

# temperature in millions of K
T6 = T / 1.0e6

# p-p chain energy generation rate [erg g^-1 s^-1]
epsilon_pp = 2.41*10**6 * rho * X**2 *(T6**(-2/3)) * np.exp(-33.8 * ((T6)**(-1/3)))

# luminosity gradient
dL_dr = 4.0 * np.pi * r**2 * rho * epsilon_pp

# enclosed luminosity
L_r = np.zeros_like(r)
for i in range(1, len(r)):
    dr = r[i] - r[i-1]
    L_r[i] = L_r[i-1] + 0.5 * (dL_dr[i] + dL_dr[i-1]) * dr

print("\nProblem N results:")
print(f"L(surface) = {L_r[-1]:.6e} erg/s")
print(f"L(surface)/L_sun = {L_r[-1]/L_sun:.6e}")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))

axs[0].plot(r_over_R, dL_dr)
axs[0].set_xlabel(r"$r/R_\odot$")
axs[0].set_ylabel(r"$dL/dr$ [erg s$^{-1}$ cm$^{-1}$]")
axs[0].set_title("Luminosity Gradient")

axs[1].plot(r_over_R, L_r / L_sun)
axs[1].set_xlabel(r"$r/R_\odot$")
axs[1].set_ylabel(r"$L(r)/L_\odot$")
axs[1].set_title("Luminosity Generated Within Radius $r$")

plt.tight_layout()
plt.show()


# Problem O

sigma_SB = 5.670374419e-5   # erg cm^-2 s^-1 K^-4

# total luminosity of the model star
L_model = L_r[-1]

# effective temperature from Stefan-Boltzmann law
T_eff = (L_model / (4.0 * np.pi * R_sun**2 * sigma_SB))**0.25

print("\nProblem O results:")
print(f"L = {L_model:.6e} erg/s")
print(f"L/L_sun = {L_model / L_sun:.6e}")
print(f"T_eff = {T_eff:.6e} K")

# =================================================
# Problem Q Add-On
# paste this AFTER your current Hmwk6.py code
# =================================================

def load_mesa_present(filename):
    """
    Load Sun_MESA_present.txt and return the needed columns.
    Assumes the file is in the same folder as this script.
    """
    with open(filename, "r", encoding="utf-8") as f:
        lines = f.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        if ("radius" in line and "pressure" in line and "logT" in line
                and "logRho" in line and "luminosity" in line):
            header_idx = i
            break

    if header_idx is None:
        raise RuntimeError("Could not find the MESA zone-data header in Sun_MESA_present.txt")

    headers = lines[header_idx].split()
    data_lines = [line.split() for line in lines[header_idx + 1:] if line.strip()]

    mesa = {h: [] for h in headers}
    for row in data_lines:
        if len(row) < len(headers):
            continue
        for h, val in zip(headers, row):
            mesa[h].append(float(val))

    for h in headers:
        mesa[h] = np.array(mesa[h], dtype=float)

    # MESA profile is usually surface -> center, so reverse it
    for h in headers:
        mesa[h] = mesa[h][::-1]

    return mesa


# -------------------------------------------------
# Problem Q
# -------------------------------------------------

# follow up Problem P with the new n = 3 polytrope
n_Q = 3
gamma_Q = 5/3
mu_Q = 0.61
X_Q = 0.70

# solve Lane-Emden again, reusing the same class and workflow
p_Q = Polytrope(n_Q)
p_Q.solve(h=0.001)

xi1_Q, mass_coeff_Q = p_Q.surface_properties()

xi_vals_Q = p_Q.xi_vals
q_vals_Q = p_Q.q_vals

mask_Q = xi_vals_Q <= xi1_Q
xi_Q = xi_vals_Q[mask_Q]
D_Q = q_vals_Q[mask_Q, 0]

r_Q = (xi_Q / xi1_Q) * R_sun
r_over_R_Q = r_Q / R_sun

# central quantities
rho_c_Q = (M_sun * xi1_Q**3) / (4 * np.pi * R_sun**3 * mass_coeff_Q)
P_c_Q   = (G * M_sun**2 * xi1_Q**4) / (4 * np.pi * (n_Q + 1) * R_sun**4 * mass_coeff_Q**2)
T_c_Q   = (P_c_Q * mu_Q * m_H) / (rho_c_Q * k_B)

# profiles
rho_Q = rho_c_Q * D_Q**n_Q
P_Q   = P_c_Q * D_Q**(n_Q + 1)
T_Q   = T_c_Q * D_Q

# convective instability criterion
# for this polytrope, (T/P)(dP/dT) = n + 1 exactly
C_Q = np.full_like(r_Q, (n_Q + 1) - gamma_Q / (gamma_Q - 1))

print("\nProblem Q polytrope results:")
print(f"n = {n_Q}")
print(f"xi1 = {xi1_Q:.6f}")
print(f"-xi1^2 dD/dxi at xi1 = {mass_coeff_Q:.6f}")
print(f"rho_c = {rho_c_Q:.6e} g/cm^3")
print(f"P_c   = {P_c_Q:.6e} dyn/cm^2")
print(f"T_c   = {T_c_Q:.6e} K")

# -------------------------------------------------
# energy generation: p-p + CNO
# -------------------------------------------------

T6_Q = T_Q / 1.0e6

# same p-p expression you used in HW6
epsilon_pp_Q = 2.41e6 * rho_Q * X_Q**2 * (T6_Q**(-2/3)) * np.exp(-33.8 * (T6_Q**(-1/3)))

# CNO term in cgs
# use a typical solar CNO catalyst mass fraction
X_CNO = 0.01
epsilon_cno_Q = 8.67e27 * rho_Q * X_Q * X_CNO * (T6_Q**(-2/3)) * np.exp(-152.28 * (T6_Q**(-1/3)))

epsilon_total_Q = epsilon_pp_Q + epsilon_cno_Q

# luminosity gradient
dL_dr_Q = 4.0 * np.pi * r_Q**2 * rho_Q * epsilon_total_Q

# enclosed luminosity
L_r_Q = np.zeros_like(r_Q)
for i in range(1, len(r_Q)):
    dr = r_Q[i] - r_Q[i-1]
    L_r_Q[i] = L_r_Q[i-1] + 0.5 * (dL_dr_Q[i] + dL_dr_Q[i-1]) * dr

print(f"L(surface) = {L_r_Q[-1]:.6e} erg/s")
print(f"L(surface)/L_sun = {L_r_Q[-1]/L_sun:.6e}")
print(f"central eps_pp  = {epsilon_pp_Q[0]:.6e} erg g^-1 s^-1")
print(f"central eps_cno = {epsilon_cno_Q[0]:.6e} erg g^-1 s^-1")
print(f"central eps_cno / eps_pp = {epsilon_cno_Q[0] / epsilon_pp_Q[0]:.6e}")

# -------------------------------------------------
# load present-day solar MESA model
# -------------------------------------------------

mesa = load_mesa_present("Sun_MESA_present.txt")

r_mesa = mesa["radius"]                  # in R_sun
rho_mesa = 10.0**mesa["logRho"]          # g/cm^3
P_mesa = mesa["pressure"]                # dyn/cm^2
T_mesa = 10.0**mesa["logT"]              # K
L_mesa = mesa["luminosity"]              # in L_sun

# MESA gives gradT = dlnT/dlnP, so dlnP/dlnT = 1/gradT
C_mesa = 1.0 / mesa["gradT"] - gamma_Q / (gamma_Q - 1)

# luminosity gradient from the tabulated luminosity profile
dL_dr_mesa = np.gradient(L_mesa * L_sun, r_mesa * R_sun)

# -------------------------------------------------
# plots: compare new polytrope to MESA Sun
# -------------------------------------------------

fig, axs = plt.subplots(2, 2, figsize=(12, 9))

axs[0, 0].plot(r_over_R_Q, rho_Q, label="n = 3 polytrope")
axs[0, 0].plot(r_mesa, rho_mesa, label="MESA Sun")
axs[0, 0].set_xlabel(r"$r/R_\odot$")
axs[0, 0].set_ylabel(r"$\rho(r)$ [g cm$^{-3}$]")
axs[0, 0].set_title("Density Profile")
axs[0, 0].legend(frameon=False)

axs[0, 1].plot(r_over_R_Q, P_Q, label="n = 3 polytrope")
axs[0, 1].plot(r_mesa, P_mesa, label="MESA Sun")
axs[0, 1].set_xlabel(r"$r/R_\odot$")
axs[0, 1].set_ylabel(r"$P(r)$ [dyn cm$^{-2}$]")
axs[0, 1].set_title("Pressure Profile")
axs[0, 1].legend(frameon=False)

axs[1, 0].plot(r_over_R_Q, T_Q, label="n = 3 polytrope")
axs[1, 0].plot(r_mesa, T_mesa, label="MESA Sun")
axs[1, 0].set_xlabel(r"$r/R_\odot$")
axs[1, 0].set_ylabel(r"$T(r)$ [K]")
axs[1, 0].set_title("Temperature Profile")
axs[1, 0].legend(frameon=False)

axs[1, 1].plot(r_over_R_Q, C_Q, label="n = 3 polytrope")
axs[1, 1].plot(r_mesa, C_mesa, label="MESA Sun")
axs[1, 1].axhline(0.0, linestyle='--')
axs[1, 1].set_xlabel(r"$r/R_\odot$")
axs[1, 1].set_ylabel(r"$C(r)$")
axs[1, 1].set_title("Convective Instability Criterion")
axs[1, 1].legend(frameon=False)

plt.tight_layout()
plt.show()

fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))

axs[0].plot(r_over_R_Q, dL_dr_Q, label="n = 3 polytrope")
axs[0].plot(r_mesa, dL_dr_mesa, label="MESA Sun")
axs[0].set_xlabel(r"$r/R_\odot$")
axs[0].set_ylabel(r"$dL/dr$ [erg s$^{-1}$ cm$^{-1}$]")
axs[0].set_title("Luminosity Gradient")
axs[0].legend(frameon=False)

axs[1].plot(r_over_R_Q, L_r_Q / L_sun, label="n = 3 polytrope")
axs[1].plot(r_mesa, L_mesa, label="MESA Sun")
axs[1].set_xlabel(r"$r/R_\odot$")
axs[1].set_ylabel(r"$L(r)/L_\odot$")
axs[1].set_title("Luminosity Generated Within Radius $r$")
axs[1].legend(frameon=False)

plt.tight_layout()
plt.show()