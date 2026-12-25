"""Physics functions for the quantum measurement time bound.

The main result: no measurement with N distinguishable outcomes can finish faster than

    tau_M >= ln(N) / (2 * pi * gamma)

where gamma is the system-environment coupling in Hz. It comes from a
channel-capacity argument together with Landauer's principle.

All functions accept scalars or NumPy arrays and return the same shape.
"""

import numpy as np

TWO_PI = 2.0 * np.pi


def tau_measurement(N, gamma):
    """Measurement time bound for N distinguishable outcomes.

    Parameters
    ----------
    N : float or array_like
        Number of distinguishable outcomes.
    gamma : float or array_like
        System-environment coupling in Hz.

    Returns
    -------
    float or ndarray
        tau_M = ln(N) / (2 * pi * gamma)  [seconds]
    """
    return np.log(N) / (TWO_PI * gamma)


def tau_objectivity(d_S, R, gamma):
    """Quantum Darwinism objectivity timescale.

    Parameters
    ----------
    d_S : float or array_like
        System Hilbert-space dimension.
    R : float or array_like
        Redundancy (number of environment fragments).
    gamma : float or array_like
        Coupling in Hz.

    Returns
    -------
    float or ndarray
        tau_obj = ln(d_S * R) / (2 * pi * gamma)  [seconds]
    """
    return np.log(d_S * R) / (TWO_PI * gamma)


def tau_syndrome(d, gamma):
    """Surface-code syndrome measurement time.

    Uses n_k = d stabilizers per syndrome cycle.

    Parameters
    ----------
    d : float or array_like
        Surface-code distance.
    gamma : float or array_like
        Coupling in Hz.

    Returns
    -------
    float or ndarray
        tau_syn = d * ln(2) / (2 * pi * gamma)  [seconds]
    """
    return d * np.log(2) / (TWO_PI * gamma)


def tau_circuit_qed(chi, n_bar):
    """Dispersive readout bound for circuit QED.

    The effective coupling is chi * sqrt(n_bar), where chi is the dispersive
    shift (Hz) and n_bar is the mean intracavity photon number.

    Parameters
    ----------
    chi : float or array_like
        Dispersive shift in Hz.
    n_bar : float or array_like
        Mean intracavity photon number.

    Returns
    -------
    float or ndarray
        tau = ln(2) / (2 * pi * chi * sqrt(n_bar))  [seconds]
    """
    gamma_eff = chi * np.sqrt(n_bar)
    return np.log(2) / (TWO_PI * gamma_eff)


def tau_metrology(N, gamma):
    """N-level phase-resolution bound (same formula as tau_measurement).

    Separate name for the metrology context.

    Parameters
    ----------
    N : float or array_like
        Number of phase levels.
    gamma : float or array_like
        Coupling in Hz.

    Returns
    -------
    float or ndarray
        tau = ln(N) / (2 * pi * gamma)  [seconds]
    """
    return np.log(N) / (TWO_PI * gamma)


def snr(chi, tau, n_bar, kappa):
    """Heterodyne readout signal-to-noise ratio.

    SNR = 2 * chi * tau * sqrt(n_bar / kappa).

    Parameters
    ----------
    chi : float or array_like
        Dispersive shift in Hz.
    tau : float or array_like
        Integration time in seconds.
    n_bar : float or array_like
        Mean intracavity photon number.
    kappa : float or array_like
        Cavity linewidth in Hz.

    Returns
    -------
    float or ndarray
        SNR (dimensionless).
    """
    return 2.0 * chi * tau * np.sqrt(n_bar / kappa)


def fidelity(tau, tau_M, gamma_sat=None):
    """Piecewise fidelity model.

    Linear rise below tau_M, exponential saturation above. gamma_sat defaults
    to 5 / tau_M.

    Parameters
    ----------
    tau : float or array_like
        Integration time(s) in seconds.
    tau_M : float
        Measurement bound time in seconds.
    gamma_sat : float, optional
        Saturation rate. Defaults to 5 / tau_M.

    Returns
    -------
    float or ndarray
        Fidelity F in [0.5, 1.0], same shape as tau.
    """
    tau = np.asarray(tau, dtype=float)
    if gamma_sat is None:
        gamma_sat = 5.0 / tau_M
    below = tau < tau_M
    F = np.empty_like(tau)
    F[below] = 0.5 + 0.5 * (tau[below] / tau_M)
    dt = tau[~below] - tau_M
    F[~below] = 1.0 - np.exp(-gamma_sat * dt)
    return F
