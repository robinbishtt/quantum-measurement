# Quantum Measurement Time Bound

The main result: no measurement with N distinguishable outcomes can finish faster than

```
τ_M ≥ ln(N) / (2π γ)
```

where γ is the system-environment coupling in Hz. It comes from a channel-capacity
argument together with Landauer's principle.

---

## Files

```
src/python/
  bound.py        physics functions (Python)
  plots.py        figure generation (Python)
  test_bound.py   9 numerical tests (Python)

src/matlab/
  tau_measurement.m    measurement bound
  tau_objectivity.m    quantum Darwinism timescale
  tau_syndrome.m       surface-code syndrome time
  tau_circuit_qed.m    dispersive readout bound
  tau_metrology.m      N-level phase-resolution bound
  snr.m                heterodyne SNR
  fidelity.m           piecewise fidelity model
  plots.m              figure generation (MATLAB / Octave)
  run_tests.m          verify the .m functions

figures/
  eps/
    f1_model.eps   f2_Nscale.eps   f3_gamma.eps   f4_fidelity.eps   f5_darwin.eps
  png/
    f1_model.png   f2_Nscale.png   f3_gamma.png   f4_fidelity.png   f5_darwin.png
```

`bound.py` has all the formulas as plain Python functions. In goes a number, out comes
a number. No classes, no framework.

`plots.py` generates the five figures and writes both EPS (for the paper) and PNG
(for previewing) to `assets/`.

---

## Requirements

Python 3.8+, numpy, matplotlib.  (MATLAB/Octave: any recent version; the
`.m` files also run in GNU Octave.)

---

## Running

```bash
# Python
cd src/python
python3 plots.py                    # generate all figures -> figures/eps/ and figures/png/
python3 -m unittest test_bound -v   # run tests

# MATLAB / Octave
cd src/matlab
octave --no-gui --quiet plots.m     # generate all figures
octave --no-gui --quiet run_tests.m # verify the .m functions
```

Figures are generated at journal size (single-column, landscape, ~3.4×2.1 in,
300-DPI PNG + vector EPS) in `figures/png/` and `figures/eps/`.

---

## Functions

`tau_measurement(N, gamma)` — the main bound. N outcomes, gamma in Hz.

`tau_objectivity(d_S, R, gamma)` — objectivity time from quantum Darwinism.
d_S is the system Hilbert space dimension, R is the redundancy.

`tau_syndrome(d, gamma)` — syndrome measurement time for a distance-d surface code.
Uses n_k = d stabilizers per syndrome cycle.

`tau_circuit_qed(chi, n_bar)` — bound for dispersive readout. Effective coupling is χ√n̄,
where χ is the dispersive shift (Hz) and n̄ is the mean intracavity photon number.

`tau_metrology(N, gamma)` — same formula as tau_measurement; separate name for the
metrology context.

`snr(chi, tau, n_bar, kappa)` — heterodyne SNR: 2χτ√(n̄/κ).

`fidelity(tau, tau_M, gamma_sat)` — piecewise fidelity model. Linear below τ_M,
exponential saturation above. gamma_sat defaults to 5/τ_M.

---

## Tests

Nine cases:

| Test | Parameters | Expected |
|------|-----------|----------|
| Cavity QED | γ/2π = 1 GHz, N = 2 | 0.110 ns |
| Weak coupling | γ/2π = 1 kHz, N = 2 | 110 μs |
| Optical lattice | γ/2π = 100 Hz, N = 2 | 1.10 ms |
| Circuit QED | χ/2π = 2 MHz, n̄ = 4 | 27.6 ns |
| Surface code | d = 11, γ/2π = 1 GHz | 1.21 ns |
| Metrology | N = 10⁶, γ/2π = 1 GHz | 2.20 ns |
| Darwinism | d_S = 10²³, R = 10²⁰, γ = 10¹⁴ | 0.158 ps |
| Log scaling | τ(N=4) / τ(N=2) | 2.000 |
| Gamma scaling | τ(γ) / τ(2γ) | 2.000 |

**Correction from the paper:** the objectivity timescale is 0.158 ps, not 0.36 ps.
The supplementary wrote "99 ln 10" for ln(10²³ × 10²⁰), but that product is 10⁴³,
so the correct factor is 43 ln 10. The code uses the right number.

---

## Figures

### Measurement model

![model schematic](figures/png/f1_model.png)

System S couples to environment fragments through channel E_t. The bound says the
environment needs at least τ_M to collect enough information to tell N outcomes apart.

### Bound vs number of outcomes

![tau_M vs N](figures/png/f2_Nscale.png)

τ_M vs N at γ/2π = 1 GHz. Binary measurements land at 0.11 ns; 10⁶ outcomes push it
to ~2.2 ns.

### Bound vs coupling strength

![tau_M vs gamma](figures/png/f3_gamma.png)

τ_M vs γ at N = 2, from optical-lattice couplings (100 Hz, ~1 ms timescales) up
through NV centers to circuit QED (10⁹ Hz, sub-nanosecond).

### Fidelity vs integration time

![fidelity vs tau](figures/png/f4_fidelity.png)

Fidelity vs integration time for three coupling strengths. Below τ_M the fidelity
can't hit 1, regardless of measurement power. Above it, exponential saturation.

### Objectivity timescale

![objectivity timescale](figures/png/f5_darwin.png)

Objectivity timescale vs redundancy R for several system sizes, at γ = 10¹⁴ s⁻¹.
Even at d_S = 10²³ and R = 10²⁰, the number is ~0.16 ps.

---

## License

MIT.
