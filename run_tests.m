function run_tests()
%RUN_TESTS  Verify the MATLAB physics functions against known values.
fprintf('=== MATLAB/Octave physics-function tests ===\n\n');

fails = 0;

function res = check(name, got, exp, rtol)
    rel = abs(got-exp)/abs(exp);
    ok = (rel <= rtol);
    fprintf('%-28s got = %.6e  exp = %.6e  relerr = %.2e  %s\n', ...
        name, got, exp, rel, ok, 'PASS');
    if ~ok
        fprintf('   >>> FAIL\n');
        res = 1;
    else
        res = 0;
    end
end

fails = 0;
fails = fails + check('cavity_qed',      tau_measurement(2,1e9),      1.1032e-10, 1e-3);
fails = fails + check('weak_coupling',   tau_measurement(2,1e3),      1.1032e-4,  1e-3);
fails = fails + check('optical_lattice', tau_measurement(2,100),      1.1032e-3,  1e-3);
fails = fails + check('circuit_qed',     tau_circuit_qed(2e6,4),      2.757e-8,   1e-2);
fails = fails + check('surface_code',    tau_syndrome(11,1e9),        1.2135e-9,  1e-2);
fails = fails + check('metrology',       tau_metrology(1e6,1e9),      2.1972e-9,  1e-2);
fails = fails + check('objectivity',     tau_objectivity(1e23,1e20,1e14), 1.5757e-13, 1e-2);

t2 = tau_measurement(2,1e9); t4 = tau_measurement(4,1e9);
fails = fails + check('log_scaling(t4/t2)', t4/t2, 2.0, 1e-6);
tg1 = tau_measurement(2,1e9); tg2 = tau_measurement(2,2e9);
fails = fails + check('gamma_scaling', tg1/tg2, 2.0, 1e-6);

fprintf('\n%d test(s) FAILED.\n', fails);
if fails==0, fprintf('All tests PASS.\n'); end
end
