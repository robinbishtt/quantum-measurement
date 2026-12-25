function F = fidelity(tau, tau_M, gamma_sat)
%FIDELITY Piecewise fidelity model.
%
%   F = fidelity(tau, tau_M, gamma_sat) returns a linear rise below tau_M
%   and exponential saturation above. If gamma_sat is omitted it defaults
%   to 5 / tau_M.
%
%       below tau_M : F = 0.5 + 0.5 * (tau / tau_M)
%       above tau_M : F = 1 - exp(-gamma_sat * (tau - tau_M))
%
%   tau   - integration time(s) in seconds (scalar or array)
%   tau_M - measurement bound time in seconds (scalar)
%   gamma_sat - saturation rate in Hz (optional, default 5/tau_M)

    if nargin < 3 || isempty(gamma_sat)
        gamma_sat = 5 / tau_M;
    end

    tau = double(tau(:));
    F = zeros(size(tau));
    below = tau < tau_M;
    F(below) = 0.5 + 0.5 * (tau(below) ./ tau_M);
    dt = tau(~below) - tau_M;
    F(~below) = 1 - exp(-gamma_sat * dt);
    % restore original shape (column vector output)
end
