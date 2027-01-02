function [sets, comps, children] = eegprep_test_std_substudy_excluded()
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
EEG = pop_loadset(fullfile(root, 'sample_data', 'eeglab_data_epochs_ica.set'));
part = pop_select(EEG, 'trial', 1:17);
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
commands = cell(1, 3);
for k = 1:3
    part.subject = sprintf('S0%d', k);
    ALLEEG(k) = pop_saveset(part, 'filename', sprintf('s%d.set', k), 'filepath', folder);
    commands{k} = {'index', k, 'subject', part.subject, 'session', 1, 'comps', 1:2};
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'Subset', 'updatedat', 'on', 'commands', commands);
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, 'components', 'scalp', 'on');
[STUDY, ALLEEG] = std_preclust(STUDY, ALLEEG, 1, {'scalp','npca',2});
[STUDY, ALLEEG] = std_substudy(STUDY, ALLEEG, 'dataset', [1 2], 'rmdat', 'off');
sets = STUDY.cluster(1).sets;
comps = STUDY.cluster(1).comps;
STUDY = std_createclust(STUDY, ALLEEG, 'clusterind', [1 1 2 2]);
children = [STUDY.cluster(2).sets; STUDY.cluster(3).sets];
end
