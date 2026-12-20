% Reference values for tests/test_eeg_interp.py::TestEegInterpPlanarGeometry.
theta  = [-140 -75 -20 35 90 160 10 -110]; radius = [0.42 0.31 0.48 0.20 0.37 0.45 0.12 0.26];
t = 0:3; data = 30*sin(0.7*(1:8)' + 0.9*t) + 5*(1:8)' - 2*t;
bad = [4 7]; good = setdiff(1:8, bad);
[x, y] = pol2cart(theta*pi/180, radius);   % eeg_interp.m with the fix of sccn/eeglab#1057
ref = zeros(2, 4);
for k = 1:4, ref(:, k) = griddata(y(good), x(good), data(good, k)', y(bad), x(bad), 'v4'); end
fprintf('%.17g, %.17g, %.17g, %.17g\n', ref');
