import numpy as np
import matplotlib.pyplot as plt

# Physical constants (CGS)
pi = np.pi
c  = 2.99792458e10          # cm/s
h  = 6.62607015e-27         # erg*s
kB = 1.380649e-16           # erg/K
me = 9.10938356e-28         # g
e  = 4.80320471257e-10      # statC (esu)
mH = 1.67355
    nu = np.asarray(nu, dtype=float)

    # nu_1 = (2 pi^2 m_e e^4) / h^3  (from the sheet)
    nu1 = (2.0 * pi**2 * me * e**4) / (h**3)

    # prefactor = (64 pi^4 m_e e^10) / (3 sqrt(3) h^6 c)  (from the sheet)
    pref = (64.0 * pi**4 * me * e**10) / (3.0 * np.sqrt(3.0) * h**6 * c)

    # B = (2 pi^2 m_e e^4) / (h^2 kT)  (from the sheet)
    B = (2.0 * pi**2 * me * e**4) / (h**2 * kB * T)

    sigma = np.zeros_like(nu)

    # Vectorize over nu; loop over n (n isn't that large)
    for n in range(1, nmax + 1):
        nu_n = nu1 / (n**2)                     # threshold frequency for level n
        pop_factor = np.exp(-B * (1.0 - 1.0/(n**2)))   # thermal population factor
        # apply threshold: only contribute where nu >= nu_n
        mask = (nu >= nu_n)
        if np.any(mask):
            sigma[mask] += pref * (1.0 / (nu[mask]**3 * n**3)) * pop_factor

    return sigma

def kappa_nu(nu, T, mu=1.0, nmax=50):
    """
    Bound-free opacity kappa_nu = sigma_nu / (mu m_H)  (from the sheet).
    Units: cm^2 / g
    """
    return sigma_nu_total(nu, T, nmax=nmax) / (mu * mH)

def rosseland_planck_weighted(T, mu=1.0, nmax=50, x_max=50.0, Nx=40000):
    """
    Computes the mean opacity defined on the sheet (Problem H b):
        1/kbar = [ ∫ (B_nu(T)/kappa_nu) dnu ] / [ ∫ B_nu(T) dnu ].

    Do it in dimensionless x = h nu / (kT) for numerical stability.
    """
    # dimensionless grid
    x = np.linspace(1e-6, x_max, Nx)
    nu = (kB * T / h) * x
    dnu_dx = (kB * T / h)

    Bnu = planck_Bnu(nu, T)
    kap = kappa_nu(nu, T, mu=mu, nmax=nmax)

    # Integrals in nu become integrals in x times dnu/dx
    num = np.trapz((Bnu / kap) * dnu_dx, x)
    den = np.trapz(Bnu * dnu_dx, x)

    inv_kbar = num / den
    return 1.0 / inv_kbar

def main():
    # --- user settings ---
    T = 5800.0
    mu = 1.0      # set to ~1.3 if your course wants solar-mixture mass per H
    nmax_plot = 60

    # (a) Plot kappa_nu between 1e14 and 1e16 Hz
    nu_plot = np.logspace(14, 16, 800)
    kap_plot = kappa_nu(nu_plot, T, mu=mu, nmax=nmax_plot)

    plt.figure()
    plt.loglog(nu_plot, kap_plot)
    plt.xlabel(r"Frequency $\nu$ (Hz)")
    plt.ylabel(r"Bound-free opacity $\kappa_\nu$ (cm$^2$/g)")
    plt.title(f"Hydrogen bound-free opacity (T={T:.0f} K, mu={mu}, nmax={nmax_plot})")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

    # (b) Mean opacity using Planck-weighting (as defined on the sheet)
    print("\n--- Problem H(b): Planck-weighted 'Rosseland mean' (per sheet) ---")
    for nmax in [30, 50, 80, 120]:
        kbar = rosseland_planck_weighted(T, mu=mu, nmax=nmax, x_max=50.0, Nx=30000)
        print(f"nmax={nmax:3d}  ->  kbar = {kbar:.6e}  cm^2/g")

    # recommended "final" (pick last one if converged)
    kbar_final = rosseland_planck_weighted(T, mu=mu, nmax=120, x_max=50.0, Nx=40000)
    print(f"\nFinal (nmax=120): kbar = {kbar_final:.6e} cm^2/g")

if __name__ == "__main__":
    main()