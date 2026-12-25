function s = snr(chi, tau, n_bar, kappa)
%SNR Heterodyne readout signal-to-noise ratio.
%
%   s = snr(chi, tau, n_bar, kappa) returns
%
%       SNR = 2 * chi * tau * sqrt(n_bar / kappa)      [dimensionless]
%
%   chi    - dispersive shift in Hz
%   tau    - integration time in seconds
%   n_bar  - mean intracavity photon number
%   kappa  - cavity linewidth in Hz

    s = 2 * chi .* tau .* sqrt(n_bar ./ kappa);
end
