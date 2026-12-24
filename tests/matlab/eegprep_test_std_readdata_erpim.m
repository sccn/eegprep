function [image, times, events, subjects, conditions, labels, activations] = eegprep_test_std_readdata_erpim(filename, kind, varargin)
% Read channel or component images from a sample dataset or a writable N400 STUDY.
% The seventh output holds the component activations of the sample dataset that the images were built from.
subjects = {};
conditions = {};
labels = {};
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
opts = {'erpim', 'on', 'recompute', 'on', 'erpimparams', varargin};
if strcmp(kind, 'components')
    [STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, 'components', 'allcomps', 'on', opts{:});
    selection = {'clusters', 1};
    if nargout > 6
        % std_readfile.m line 402 evaluates one stored eeg_getdatact command per component.
        commands = load('-mat', fullfile(folder, 'S01.icaerpim'));
        for index = size(ALLEEG.icaweights, 1):-1:1
            activations(index, :, :) = eval(commands.(sprintf('comp%d', index)));
        end
    end
else
    labels = {ALLEEG(1).chanlocs.labels};
    [STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {}, opts{:});
    selection = {'channels', labels};
end
STUDY = pop_erpimparams(STUDY, 'default');
[~, cells, times, ~, ev] = std_readdata(STUDY, ALLEEG, selection{:}, 'datatype', 'erpim');
image = double(cat(5, cells{:}));
times = double(times);
events = double(ev{1});
end
