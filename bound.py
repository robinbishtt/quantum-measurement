import numpy as np

TWO_PI = 2.0 * np.pi


def tau_measurement(N, gamma):
    # lower bound: ln(N)/(2πγ)
    return np.log(N) / (TWO_PI * gamma)


def tau_objectivity(d_S, R, gamma):
    # quantum Darwinism timescale
    return np.log(d_S * R) / (TWO_PI * gamma)


def tau_syndrome(d, gamma):
    # surface code, n_k = d per cycle
    return d * np.log(2) / (TWO_PI * gamma)


def tau_circuit_qed(chi, n_bar):
    # effective coupling: chi * sqrt(n_bar)
    gamma_eff = chi * np.sqrt(n_bar)
    return np.log(2) / (TWO_PI * gamma_eff)


def tau_metrology(N, gamma):
    # N-level phase resolution
    return np.log(N) / (TWO_PI * gamma)


def snr(chi, tau, n_bar, kappa):
    # dispersive readout SNR
    return 2.0 * chi * tau * np.sqrt(n_bar / kappa)


def fidelity(tau, tau_M, gamma_sat=None):
    # piecewise fidelity model
    tau = np.asarray(tau, dtype=float)
    if gamma_sat is None:
        gamma_sat = 5.0 / tau_M
    below = tau < tau_M
    F = np.empty_like(tau)
    F[below] = 0.5 + 0.5 * (tau[below] / tau_M)
    dt = tau[~below] - tau_M
    F[~below] = 1.0 - np.exp(-gamma_sat * dt)
    return F
