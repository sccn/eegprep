function [image, times, events, subjects, conditions, labels] = eegprep_test_std_readdata_erpim(filename, varargin)
% Read all channels of a sample dataset or a writable copy of the N400 STUDY.
if endsWith(filename, '.study')
    [folder, name, ext] = fileparts(filename);
    [STUDY, ALLEEG] = pop_loadstudy('filename', [name ext], 'filepath', folder);
    STUDY = std_checkset(STUDY, ALLEEG);
    STUDY = std_selectdesign(STUDY, ALLEEG, 1);
    subjects = STUDY.design(1).cases.value;
    conditions = STUDY.design(1).variable(1).value;
else
    folder = tempname;
    mkdir(folder);
    cleanup = onCleanup(@() rmdir(folder, 's'));
    EEG = pop_loadset(filename);
    EEG = pop_saveset(EEG, 'filename', 'S01.set', 'filepath', folder);
    [STUDY, ALLEEG] = std_editset([], EEG, 'name', 'erpim', 'updatedat', 'off', ...
        'commands', { { 'index', 1, 'subject', 'S01' } });
end
labels = {ALLEEG(1).chanlocs.labels};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {}, 'erpim', 'on', 'recompute', 'on', 'erpimparams', varargin);
STUDY = pop_erpimparams(STUDY, 'default');
[~, cells, times, ~, ev] = std_readdata(STUDY, ALLEEG, 'channels', labels, 'datatype', 'erpim');
image = double(cat(5, cells{:}));
times = double(times);
events = double(ev{1});
end
