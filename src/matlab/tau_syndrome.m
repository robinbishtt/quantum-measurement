function tau = tau_syndrome(d, gamma)
%TAU_SYNDROME Surface-code syndrome measurement time.
%
%   tau = tau_syndrome(d, gamma) returns
%
%       tau_syn = d * ln(2) / (2 * pi * gamma)      [seconds]
%
%   Uses n_k = d stabilizers per syndrome cycle.
%
%   d      - surface-code distance
%   gamma  - coupling in Hz

    tau = d * log(2) ./ (2 * pi * gamma);
end
