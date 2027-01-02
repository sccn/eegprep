function [sets, comps, scores] = eegprep_test_std_preclust_shared_ica()
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
EEG = pop_loadset(fullfile(root, 'sample_data', 'eeglab_data_epochs_ica.set'));
epochs = {1:17, 18:37};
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
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'condition', 'values1', {{'c1' 'c2'}});
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, 'components', 'recompute', 'on', 'erp', 'on', 'scalp', 'on');
sets = STUDY.cluster(1).sets;
comps = STUDY.cluster(1).comps;
[STUDY, ALLEEG] = std_preclust(STUDY, ALLEEG, 1, {'scalp','npca',5,'weight',1,'abso',1});
assert(isequal(sets, STUDY.cluster(1).sets) && isequal(comps, STUDY.cluster(1).comps));
scores = STUDY.etc.preclust.preclustdata;
end
