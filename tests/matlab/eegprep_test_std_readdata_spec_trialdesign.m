function [spectra, freqs] = eegprep_test_std_readdata_spec_trialdesign(filename, varargin)
% Cz spectra by position (frequencies x subjects x levels).
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
trials = {1:17, 18:37};
for k = 1:2
    current = pop_select(EEG, 'trial', trials{k});
    current.subject = sprintf('S%02d', k);
    ALLEEG(k) = pop_saveset(current, 'filename', [current.subject '.set'], 'filepath', folder);
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'spec', 'updatedat', 'off', ...
    'commands', {{'index', 1, 'subject', 'S01'}, {'index', 2, 'subject', 'S02'}});
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'position', 'values1', {1 2});
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {}, 'spec', 'on', 'savetrials', 'on', ...
    'recompute', 'on', 'specparams', varargin);
[~, cells, freqs] = std_readdata(STUDY, ALLEEG, 'channels', {'Cz'}, 'datatype', 'spec', 'design', 1);
spectra = double(cat(3, cells{:}));
freqs = double(freqs);
end
