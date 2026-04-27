#HW5 Part J
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def LaneE(xi, y, n):
    D, phi = y #set phi as new variable for D'
    Dn = D if D > 0 else 0.0 # for some non-integer n, D can become complex; set to zero for the power
    return [phi, -(2/xi)*phi - Dn**n] #dy/dXi = [D', phi']

def solve(n, xi_max=10.0, eps=1e-8, max_step=1e-3):   #eps is a small number to avoid singularity at xi=0
    D0 = 1 - eps**2/6 + n*eps**4/120  # Series expansion near xi = 0 because of divide by zero (good with prof)
    phi0 = -eps/3 + n*eps**3/30

    def zero(xi, y): #Event function to find when D_n(xi) crosses zero, ensures boundry condition D_n(xi_1) = 0
        return y[0]

    def f(xi, y):
        return LaneE(xi, y, n)  #ivp expects a function of this form, so we wrap LaneE to include n

    return solve_ivp(f,(eps, xi_max),[D0, phi0],events=zero, max_step=max_step)

sol15 = solve(1.5)
sol3 = solve(3)

xi_15 = sol15.t_events[0][0] #t_events is a list of arrays, we take the first event and the first zero
xi_3 = sol3.t_events[0][0]

# Interpolate to get D'(xi1)
phi_15 = np.interp(xi_15, sol15.t, sol15.y[1])
phi_3 = np.interp(xi_3, sol3.t, sol3.y[1])

print(f"D'(ξ1) for n=3/2: {phi_15:.6f}")
print(f"D'(ξ1) for n=3  : {phi_3:.6f}")

#Values and Plotting
print(f"ξ1 for n=3/2: {xi_15:.6f}")
print(f"ξ1 for n=3  : {xi_3:.6f}")

plt.figure(figsize=(7, 4.8))
plt.scatter(xi_15, 0, color='black')
plt.scatter(xi_3, 0, color='black')
plt.plot(sol15.t, sol15.y[0], label=rf"$n=3/2,\ \xi_1={xi_15:.6f}$")
plt.plot(sol3.t, sol3.y[0], label=rf"$n=3,\ \xi_1={xi_3:.6f}$")
plt.xlabel(r"$\xi$")
plt.ylabel(r"$D_n(\xi)$")
plt.title("Lane–Emden solutions")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()