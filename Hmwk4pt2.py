from scipy.integrate import quad
import numpy as np

# Stable version of your function
def integrand(x):
    if x == 0: return 0  # Handle the 0/0 limit
    return (x**3 * np.exp(-x)) / (1 - np.exp(-x))

result, error = quad(integrand, 0, np.inf)
print(f"Result: {result}, Error: {error}")