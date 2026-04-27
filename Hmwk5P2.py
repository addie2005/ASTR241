from scipy.integrate import solve_ivp

def lane_emden(xi, y, n):
    D, phi = y
    if xi < 1e-10:
        return [0, -1/3]
    return [phi, -D**n - (2/xi) * phi]

def hit_surface(xi, y, n): return y[0]
hit_surface.terminal = True
hit_surface.direction = -1

n = 3
sol = solve_ivp(lane_emden, [1e-10, 15], [1.0, 0.0], args=(n,),
                events=hit_surface, rtol=1e-13, atol=1e-13)

xi_1 = sol.t_events[0][0]
D_prime_1 = sol.y_events[0][0][1]

print(f"Dimensionless Radius (xi_1): {xi_1:.12f}")
print(f"Surface Slope (D'_1): {D_prime_1:.12f}")