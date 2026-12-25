function tau = tau_measurement(N, gamma)
%TAU_MEASUREMENT Measurement time bound for N distinguishable outcomes.
%
%   tau = tau_measurement(N, gamma) returns the lower bound
%
%       tau_M = ln(N) / (2 * pi * gamma)      [seconds]
%
%   where gamma is the system-environment coupling in Hz. N and gamma may be
%   scalars or arrays of the same size.
%
%   Example: tau_measurement(2, 1e9)  % 0.110 ns

    tau = log(N) ./ (2 * pi * gamma);
end
