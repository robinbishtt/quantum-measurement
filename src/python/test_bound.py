import unittest
import numpy as np
from bound import (
    tau_measurement,
    tau_objectivity,
    tau_syndrome,
    tau_circuit_qed,
    tau_metrology,
    snr,
    fidelity,
)


class TestMeasurementBound(unittest.TestCase):

    def test_cavity_qed(self):
        # γ/2π = 1 GHz, N=2 → 0.110 ns
        tau = tau_measurement(N=2, gamma=1e9)
        np.testing.assert_allclose(tau, 1.1032e-10, rtol=1e-3)

    def test_weak_coupling(self):
        # γ/2π = 1 kHz, N=2 → 110 μs
        tau = tau_measurement(N=2, gamma=1e3)
        np.testing.assert_allclose(tau, 1.1032e-4, rtol=1e-3)

    def test_optical_lattice(self):
        # γ/2π = 100 Hz, N=2 → 1.10 ms
        tau = tau_measurement(N=2, gamma=100.0)
        np.testing.assert_allclose(tau, 1.1032e-3, rtol=1e-3)

    def test_circuit_qed_bound(self):
        # χ/2π = 2 MHz, n̄ = 4 → 27.6 ns ≈ 28 ns
        tau = tau_circuit_qed(chi=2e6, n_bar=4)
        np.testing.assert_allclose(tau, 2.757e-8, rtol=1e-2)

    def test_surface_code(self):
        # d=11 surface code, γ/2π = 1 GHz → 1.21 ns
        tau = tau_syndrome(d=11, gamma=1e9)
        np.testing.assert_allclose(tau, 1.2135e-9, rtol=1e-2)

    def test_metrology_bound(self):
        # N=10^6 phase levels, γ/2π = 1 GHz → 2.20 ns
        tau = tau_metrology(N=1e6, gamma=1e9)
        np.testing.assert_allclose(tau, 2.1972e-9, rtol=1e-2)

    def test_objectivity_timescale(self):
        # d_S=10^23, R=10^20, γ=10^14 → 0.158 ps
        tau = tau_objectivity(d_S=1e23, R=1e20, gamma=1e14)
        np.testing.assert_allclose(tau, 1.5757e-13, rtol=1e-2)

    def test_log_scaling(self):
        # τ(N=4) = 2 × τ(N=2), logarithmic in N
        tau2 = tau_measurement(N=2, gamma=1e9)
        tau4 = tau_measurement(N=4, gamma=1e9)
        np.testing.assert_allclose(tau4 / tau2, 2.0, rtol=1e-6)

    def test_gamma_scaling(self):
        # τ(γ) ∝ 1/γ
        tau1 = tau_measurement(N=2, gamma=1e9)
        tau2 = tau_measurement(N=2, gamma=2e9)
        np.testing.assert_allclose(tau1 / tau2, 2.0, rtol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
