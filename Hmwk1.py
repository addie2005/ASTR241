import numpy as np
import matplotlib.pyplot as plt

# Physical constants (SI)
kB = 1.380649e-23          # Boltzmann constant, J/K
h  = 6.62607015e-34         # Planck constant, J*s
me = 9.1093837015e-31       # electron mass, kg
mp = 1.67262192369e-27      # proton mass, kg
eV = 1.602176634e-19        # J per eV

chi_I = 13.6 * eV           # H ionization energy, J
rho = 1e-6                  # kg/m^3 (given)

def ionized_fraction(T):
    """
    Returns x = N_II / N_t from:
    x^2 + A(T) x - A(T) = 0, with A(T) = (mp/rho)*(2π me k T / h^2)^(3/2) * exp(-chi_I/(kT)).
    """
    S = (2*np.pi*me*kB*T / h**2)**(1.5) * np.exp(-chi_I/(kB*T))
    A = (mp / rho) * S
    x = (-A + np.sqrt(A**2 + 4*A)) / 2   # physical (positive) root
    return x

# Temperature range
T = np.linspace(5000, 25000, 400)
x = ionized_fraction(T)

# Plot
plt.figure()
plt.plot(T, x)
plt.xlabel("Temperature T (K)")
plt.ylabel(r"Ionized fraction $N_{II}/N_t$")
plt.title(r"Ionized hydrogen fraction vs Temperature ($\rho = 10^{-6}$ kg m$^{-3}$)")
plt.ylim(0, 1.02)
plt.grid(True)
plt.show()

