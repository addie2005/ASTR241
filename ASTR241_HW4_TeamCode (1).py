#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  3 21:04:59 2026
@author: heididonovan
"""

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
#import keyboard
import time

# Constants (cgs)
Me = 9.10938356e-28          # electron mass
Qe = 4.80320425e-10          # electron charge [esu]
h = 6.62607015e-27           # planck constant [erg*s]
k = 1.380649e-16             # boltzmann constant [erg/K]
c = 299792458 * 1e2          # speed of light [cm/s] (converted from m/s)
T = 5800                     # solar photosphere temperature [K]
u = 0.6065                   # mean molecular weight (used in kappa conversion)
Mh = 1.6735325e-24           # hydrogen mass [g]
sgnOffset = 1 #depricated


#Numerical settings
N = 500                      # upper cutoff for sum over principal quantum number n
N2 = 500                     # number of frequency grid points for plots/integrals

#Problem H(a):
#Hydrogen ionization energy for level n
En = lambda n: 2 * np.pi**2 * Me * Qe**4 / (n**2 * h**2)

#Threshold frequency for bound-free ionization from level n (nu_0(n))
def Vn(n):
    return 2 * np.pi**2 * Me * Qe**4 / (h**3 * n**2)

#effective ionization cross section sigma_n(nu,T)
def Ovn(v, n, T): #cross section threshold met
    outVal = 0
    #heaviside enforces the threshold: sigma_n = 0 if nu < nu_0(n)
    outVal += np.heaviside(v - Vn(n), 1)
    #frequency-dependent prefactor ~ 1/(nu^3 n^3), with constants in front (cgs)
    outVal *= 64 * np.pi**4 / (3 * np.sqrt(3)) * Me * Qe**10 / (h**6 * c) / (v**3 * n**3)
    #boltzmann factor for level population (thermal equilibrium weighting)
    return outVal * np.exp(-2 * np.pi**2 * Me * Qe**4 / (h**2 * k * T) * (1 - 1/n**2))

#Total effective cross section at frequency nu: sum over n up to cutoff N
def Ov(v, T): #threshold not met
    OvvT = 0
    for n in range(1, N+1):
        OvvT += Ovn(v, n, T)
    return OvvT

def OvTest(v, T): #test
    OvvT = 0
    for n in range(1, N+1):
        OvvT += Ovn(v, n, T)
    return OvvT


#Problem H(a) Plot:
#to get saw tooth -> use log-spaced frequencies 
vX = np.logspace(14, 16, N2)

#Effective cross section requested by H(a)
sigma_eff = Ov(vX, T)

#useful later
kappa_bf = sigma_eff / (u * Mh)    # [cm^2 g^-1]

#for saw tooth: use log-log so the many-orders-of-magnitude structure is visible
ovvTFig, ax1 = plt.subplots(1, 1, figsize=(6, 5))
ax1.loglog(vX, sigma_eff)

#Plot H(a) labeling
ax1.set_title(r"Problem H(a): Hydrogen bound-free cross section $\sigma_\nu(T)$ (T = 5800 K)")
ax1.set_xlabel(r"Frequency $\nu$ [Hz]")
ax1.set_ylabel(r"Cross section $\sigma_\nu$ [cm$^2$]")

ovvTFig.tight_layout()
ovvTFig.savefig("ovvt.png")



#Problem H(b):
#Frequency bounds + step size for integrals/plots in Problem I
vMin = 1e11 + 10             #lower frequency bound (avoid exactly 0)
vMax = 1e16                  #upper frequency bound
dV = (vMax - vMin) / N2      #frequency step size for simple sum integrals

#Planck function B_nu(T) [cgs units]
def BvT(v, T): #bb function
    x = h * v / (k * T)
    return 2 * h * v**3 / c**2 / np.expm1(x)

vX2 = np.linspace(vMin, vMax, N2)

#Convert cross section to opacity kappa_nu using kappa = sigma / (mu * m_H)
kv = Ov(vX2, T) / (u * Mh)

#Analytic integral of Planck function over all frequencies
intBvT0Inf = 2 * np.pi**4 * k**4 * T**4 / (15 * h**3 * c**2)

#Numerical check 
testInt = np.trapezoid(BvT(vX2, T), vX2)

#Integrand for Planck-weighted harmonic mean style: B_nu / kappa_nu
intermediateStep = BvT(vX2, T) / kv

#Plot: Planck function vs frequency (sanity check)
bvtFig, ax2 = plt.subplots(1, 1, figsize=(5, 5))
ax2.semilogx(vX2, BvT(vX2, T))

#Plot labeling: Planck function used for weighting in Rosseland mean work
ax2.set_title(r"Planck function $B_\nu(T)$ (weighting check; T = 5800 K)")
ax2.set_xlabel(r"Frequency $\nu$ [Hz]")
ax2.set_ylabel(r"$B_\nu$ [erg s$^{-1}$ cm$^{-2}$ sr$^{-1}$ Hz$^{-1}$]")

bvtFig.savefig("bvt.png")

#dimensionless substitution x=h*nu/(kT)
x_min = 1.05 * (h * Vn(N) / (k * T))   #start just above the smallest threshold in the truncated sum
x_max = 60.0                          #big enough that Planck weighting is negligible
Nx = 5000                             #integration resolution

x = np.linspace(x_min, x_max, Nx)
nu_x = x * k * T / h                  #nu(x)
dnu_dx = k * T / h                    #Jacobian dnu/dx

# Opacity on the integration grid
kappa_x = Ov(nu_x, T) / (u * Mh)      #kappa_nu(x)

# H(b) numerator
B_x = BvT(nu_x, T)
num_Hb = np.trapezoid((B_x / kappa_x) * dnu_dx, x)

#Planck-weighted mean opacity:
rosselandMean = (num_Hb / intBvT0Inf)**-1
print("H(b) Rosseland mean opacity (Planck-weighted):", rosselandMean) #H(b)



#Problem I(a): Rosseland mean opacity using dB_nu/dT weighting
#Derivative dB_nu/dT (used as the flux-weighting function for Rosseland mean)
def dBvTdT(v, T):
    x = h * v / (k * T)
    den = np.expm1(x)        # exp(x) - 1
    ex  = den + 1.0          # exp(x)
    return (2 * h**2 * v**4) / (k * T**2 * c**2) * (ex / (den**2))

vX3 = np.linspace(vMin, vMax, N2)

#Plot: dB_nu/dT vs frequency (the Rosseland weighting function)
dBvTdTFig, ax3 = plt.subplots(1, 1, figsize=(5, 5))
ax3.semilogx(vX3, dBvTdT(vX3, T))

#Plot labeling: Problem I(a) weighting function for Rosseland mean
ax3.set_title(r"Problem I(a): Rosseland weighting $\partial B_\nu/\partial T$ (T = 5800 K)")
ax3.set_xlabel(r"Frequency $\nu$ [Hz]")
ax3.set_ylabel(r"$\partial B_\nu/\partial T$ [erg s$^{-1}$ cm$^{-2}$ sr$^{-1}$ Hz$^{-1}$ K$^{-1}$]")

dBvTdTFig.savefig("dbvtdt.png")

#Integrand for Rosseland mean: (dB/dT) / kappa_nu
#use the same x-grid + kappa_x from H(b) 
dBdT_x = dBvTdT(nu_x, T)
num_Ia = np.trapezoid((dBdT_x / kappa_x) * dnu_dx, x)

#denominator 
den_Ia = (8 * np.pi**4 * k**4 * T**3) / (15 * h**3 * c**2)

rosselandMean2 = (num_Ia / den_Ia)**-1
print("I(a) Rosseland mean opacity (using dBv/dT):", rosselandMean2) #part I(a)



#Problem I(b): Flux produced by photosphere with H bound-free opacity vs gray atmosphere
# F_nu(0) ≈ π B_nu(T_e) + (π T_e / 8) * (kappa_R/kappa_nu - 1) * dB_nu/dT

#Frequency grid for flux comparison (matches H(a) range)
vFlux = vX  # reuse 1e14–1e16 logspace grid already made for H(a)

#Opacity on this grid
kappa_plot = Ov(vFlux, T) / (u * Mh)

#Gray atmosphere flux (same Teff): F_nu,gray = π B_nu
F_gray = np.pi * BvT(vFlux, T)

#Non-gray flux using Rosseland mean from I(a) (rosselandMean2 is kappa_R)
F_non_gray = np.pi * BvT(vFlux, T) + (np.pi * T / 8.0) * ((rosselandMean2 / kappa_plot) - 1.0) * dBvTdT(vFlux, T)

#Plot: non-gray vs gray flux on the same graph
fluxFig, ax4 = plt.subplots(1, 1, figsize=(7, 5))
ax4.semilogx(vFlux, F_non_gray, label="Non-gray (H bound-free opacity)")
ax4.semilogx(vFlux, F_gray, label="Gray atmosphere (same $T_{\\rm eff}$)")

ax4.set_title(r"Problem I(b): Flux $F_\nu(0)$, non-gray vs gray (T = 5800 K)")
ax4.set_xlabel(r"Frequency $\nu$ [Hz]")
ax4.set_ylabel(r"Flux $F_\nu$ [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]")
ax4.legend()

fluxFig.tight_layout()
fluxFig.savefig("I_b_flux_compare.png")
plt.show()