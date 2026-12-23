function [ersp, itc, times, freqs] = eegprep_test_std_ersp(filename, varargin)
% Channel 1 ERSP (dB, baseline before 0 ms) and ITC from the trials stored by std_ersp.
EEG = pop_loadset(filename);
EEG.data = double(EEG.data);
[X, times, freqs] = std_ersp(EEG, 'channels', 1, 'type', 'both', ...
    'savefile', 'off', 'recompute', 'on', varargin{:});
X = double(X);
P = mean(abs(X).^2, 3);
ersp = 10*log10(bsxfun(@rdivide, P, mean(P(:, times < 0), 2)));
itc = abs(mean(X ./ abs(X), 3));
times = double(times);
freqs = double(freqs);
end
