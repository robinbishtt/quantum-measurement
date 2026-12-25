function tau = tau_circuit_qed(chi, n_bar)
%TAU_CIRCUIT_QED Dispersive readout bound for circuit QED.
%
%   tau = tau_circuit_qed(chi, n_bar) returns
%
%       tau = ln(2) / (2 * pi * chi * sqrt(n_bar))      [seconds]
%
%   The effective coupling is chi * sqrt(n_bar), where chi is the dispersive
%   shift (Hz) and n_bar is the mean intracavity photon number.
%
%   chi    - dispersive shift in Hz
%   n_bar  - mean intracavity photon number

    gamma_eff = chi .* sqrt(n_bar);
    tau = log(2) ./ (2 * pi * gamma_eff);
end
