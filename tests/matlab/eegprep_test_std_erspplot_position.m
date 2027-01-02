function [cells, times, freqs, labels] = eegprep_test_std_erspplot_position(filename, split, varargin)
% Pool the position trials of one subject across one or two recordings.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_select(pop_loadset(filename), 'channel', {'Cz'});
if split
    ranges = {1:17, 18:37};
    counts = [7 10; 10 10];
else
    ranges = {1:80};
    counts = [40 40];
end
commands = cell(size(ranges));
for k = 1:numel(ranges)
    part = pop_select(EEG, 'trial', ranges{k});
    ALLEEG(k) = pop_saveset(part, 'filename', sprintf('run%d.set', k), 'filepath', folder);
    commands{k} = {'index', k, 'subject', 'S01', 'session', 1, 'condition', sprintf('run%d', k)};
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'Position', 'updatedat', 'off', 'commands', commands);
[STUDY, info] = std_maketrialinfo(STUDY, ALLEEG);
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'position', 'values1', {1 2});
labels = [STUDY.design(1).variable(1).value{:}];
assert(isequal(labels, [1 2]));
for k = 1:numel(ranges)
    positions = [info{k}.position];
    assert(isequal([sum(positions == 1), sum(positions == 2)], counts(k,:)));
    ALLEEG(k).data = double(ALLEEG(k).data);
end
% Before EEGLAB #1204, log scaling negative z scores produced complex values.
if any(strcmp(varargin, 'basenorm')) && ~contains(fileread(which('std_erspplot')), 'zscorescale')
    varargin = [varargin {'scale', 'abs'}];
end
tf = {'cycles', 0, 'nfreqs', 8, 'freqs', [5 20], 'timesout', 20, varargin{:}};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {'Cz'}, 'ersp', 'on', 'recompute', 'on', 'erspparams', tf);
[~, cells, times, freqs] = std_erspplot(STUDY, ALLEEG, 'channels', {'Cz'}, 'noplot', 'on');
cells = cellfun(@double, cells, 'UniformOutput', false);
end
