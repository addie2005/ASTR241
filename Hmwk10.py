from scipy.optimize import brentq

M1 = 0.60
M2 = 0.40
a = 1.41   # in solar radii

x_cm = M2 / (M1 + M2)

def f(x):
    return -M1/x**2 + M2/(1 - x)**2 + (M1 + M2)*(x - x_cm)

x = brentq(f, 0.01, 0.99)

l1 = x * a
l2 = (1 - x) * a

print(x)
print(l1, l2)