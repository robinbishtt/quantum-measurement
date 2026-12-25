function tau = tau_metrology(N, gamma)
%TAU_METROLOGY N-level phase-resolution bound.
%
%   tau = tau_metrology(N, gamma) returns
%
%       tau = ln(N) / (2 * pi * gamma)      [seconds]
%
%   Same formula as tau_measurement; separate name for the metrology context.
%
%   N      - number of phase levels
%   gamma  - coupling in Hz

    tau = log(N) ./ (2 * pi * gamma);
end
