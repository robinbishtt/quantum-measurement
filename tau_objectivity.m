function tau = tau_objectivity(d_S, R, gamma)
%TAU_OBJECTIVITY Quantum Darwinism objectivity timescale.
%
%   tau = tau_objectivity(d_S, R, gamma) returns
%
%       tau_obj = ln(d_S * R) / (2 * pi * gamma)      [seconds]
%
%   d_S - system Hilbert-space dimension
%   R   - redundancy (number of environment fragments)
%   gamma - coupling in Hz
%
%   Example: tau_objectivity(1e23, 1e20, 1e14)  % 0.158 ps

    tau = log(d_S .* R) ./ (2 * pi * gamma);
end
