function [maps, times, freqs, fullmaps] = eegprep_test_std_erspplot_timerange(filename, position, split)
% Compare the same precomputation before and after restricting the time axis.
if nargin < 1, filename = fullfile(pwd, 'sample_data', 'eeglab_data_epochs_ica.set'); end
if nargin < 2, position = false; end
if nargin < 3, split = false; end
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
if split
    epochs = {1:17, 18:37};
    counts = [7 10; 10 10];
else
    epochs = {1:80};
    counts = [40 40];
end
commands = cell(1, numel(epochs));
for k = 1:numel(epochs)
    part = pop_select(EEG, 'trial', epochs{k}, 'channel', {'Cz'});
    ALLEEG(k) = pop_saveset(part, 'filename', sprintf('c%d.set', k), 'filepath', folder);
    commands{k} = {'index', k, 'subject', 'S01', 'session', 1, 'condition', sprintf('c%d', k)};
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'Position', 'updatedat', 'off', 'commands', commands);
[STUDY, info] = std_maketrialinfo(STUDY, ALLEEG);
if position
    STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'position', 'values1', {1 2});
else
    STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'condition', 'values1', {'c1'});
end
for k = 1:numel(epochs)
    positions = [info{k}.position];
    assert(isequal([sum(positions == 1) sum(positions == 2)], counts(k,:)));
    ALLEEG(k).data = double(ALLEEG(k).data);
end
tf = {'cycles', 0, 'nfreqs', 8, 'freqs', [5 20], 'timesout', 20};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {'Cz'}, 'recompute', 'on', 'ersp', 'on', 'erspparams', tf);
args = {'channels', {'Cz'}, 'noplot', 'on'};
[~, before] = std_erspplot(STUDY, ALLEEG, args{:});
[~, cells, times, freqs] = std_erspplot(STUDY, ALLEEG, args{:}, 'timerange', [100 600]);
[~, after] = std_erspplot(STUDY, ALLEEG, args{:});
assert(isequal(before, after));
maps = double(cat(3, cells{:}));
fullmaps = double(cat(3, before{:}));
end
