function [erp, spectra, specfreqs, ersp, itc, times, freqs] = eegprep_test_std_precomp_two_calls(filename, varargin)
% Read the first call's channel measures from disk after a second, narrower call.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
EEG = pop_saveset(EEG, 'filename', 'S01.set', 'filepath', folder);
[STUDY, ALLEEG] = std_editset([], EEG, 'name', 'two calls', 'updatedat', 'off', ...
    'commands', { { 'index', 1, 'subject', 'S01' } });
ALLEEG.data = double(ALLEEG.data);
labels = {EEG.chanlocs(1:2).labels};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, labels, 'erp', 'on', 'spec', 'on', 'recompute', 'on');
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, labels(1), 'ersp', 'on', 'itc', 'on', ...
    'erspparams', varargin, 'recompute', 'on');
[~, erp] = std_readdata(STUDY, ALLEEG, 'channels', labels, 'datatype', 'erp');
[~, spectra, specfreqs] = std_readdata(STUDY, ALLEEG, 'channels', labels, 'datatype', 'spec');
[~, power, times, freqs] = std_readdata(STUDY, ALLEEG, 'channels', labels(1), 'datatype', 'ersp', 'singletrials', 'on');
[~, itc] = std_readdata(STUDY, ALLEEG, 'channels', labels(1), 'datatype', 'itc', 'singletrials', 'on');
erp = double(erp{1});
spectra = double(spectra{1});
% std_readdata returns linear power before the common baseline correction.
P = mean(double(power{1}), 3);
ersp = 10*log10(P ./ mean(P(:, times < 0), 2));
X = double(itc{1});
itc = abs(mean(X ./ abs(X), 3));
end
