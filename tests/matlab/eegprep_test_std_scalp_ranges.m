function [erp, spec, ersp, itc, channels] = eegprep_test_std_scalp_ranges(filename)
% Rows follow the design conditions A and B, columns follow the channel labels.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
labels = {EEG.chanlocs.labels};
channels = strjoin(labels, ',');
EEG.subject = 'S1';
EEG.condition = 'A';
ALLEEG(1) = pop_saveset(EEG, 'filename', 'A.set', 'filepath', folder);
EEG.condition = 'B';
EEG.data = 3 * EEG.data;
ALLEEG(2) = pop_saveset(EEG, 'filename', 'B.set', 'filepath', folder);
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'Scalp ranges', 'updatedat', 'off', ...
    'commands', {{'index', 1, 'subject', 'S1', 'condition', 'A'}, ...
                 {'index', 2, 'subject', 'S1', 'condition', 'B'}});
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'condition', 'values1', {'A', 'B'});
grid = {'cycles', 0, 'freqs', [8 30], 'nfreqs', 4, 'timesout', 5};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, labels, 'erp', 'on', 'spec', 'on', ...
    'ersp', 'on', 'itc', 'on', 'erspparams', grid, 'recompute', 'on');
options = {'channels', labels, 'noplot', 'on'};
[~, maps] = std_erpplot(pop_erpparams(STUDY, 'topotime', [100 200]), ALLEEG, options{:});
erp = double(vertcat(maps{:}));
[~, maps] = std_specplot(pop_specparams(STUDY, 'topofreq', [8.1 11.9]), ALLEEG, options{:});
spec = double(vertcat(maps{:}));
STUDY = pop_erspparams(STUDY, 'topotime', [0 600], 'topofreq', [8.1 19.9], 'subbaseline', 'off');
[~, maps] = std_erspplot(STUDY, ALLEEG, options{:});
ersp = double(vertcat(maps{:}));
[~, maps] = std_itcplot(STUDY, ALLEEG, options{:});
itc = double(vertcat(maps{:}));
end
