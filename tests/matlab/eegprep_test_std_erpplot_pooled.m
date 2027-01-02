function [erp, times, comps, control] = eegprep_test_std_erpplot_pooled()
% Compare a single recording with two conditions sharing its decomposition.
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
EEG = pop_loadset(fullfile(root, 'sample_data', 'eeglab_data_epochs_ica.set'));
[control, controlTimes, controlComps] = read_cluster(EEG, {1:37});
[erp, times, comps] = read_cluster(EEG, {1:17, 18:37});
assert(isequal(times, controlTimes) && isequal(comps, controlComps));
end

function [erp, times, comps] = read_cluster(EEG, epochs)
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
commands = cell(1, numel(epochs));
for k = 1:numel(epochs)
    part = pop_select(EEG, 'trial', epochs{k});
    ALLEEG(k) = pop_saveset(part, 'filename', sprintf('c%d.set', k), 'filepath', folder);
    commands{k} = {'index', k, 'subject', 'S01', 'session', 1, 'condition', sprintf('c%d', k)};
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'pooled', 'updatedat', 'off', 'commands', commands);
if numel(epochs) == 1
    STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'none');
else
    STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'condition', 'values1', {{'c1' 'c2'}});
end
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, 'components', 'recompute', 'on', 'erp', 'on', 'scalp', 'on');
[STUDY, cells, times] = std_erpplot(STUDY, ALLEEG, 'clusters', 1, 'noplot', 'on');
assert(isscalar(cells));
erp = double(cells{1});
comps = STUDY.cluster(1).comps;
end
