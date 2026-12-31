function [cells, times, freqs, labels] = eegprep_test_std_erspplot_position(filename, split, trialbase, scale, baseline)
% Compare position cells for one recording or two runs of the same subject.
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
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'position', 'values1', {1 2});
labels = [STUDY.design(1).variable(1).value{:}];
assert(isequal(labels, [1 2]));
for k = 1:numel(epochs)
    positions = [info{k}.position];
    assert(isequal([sum(positions == 1) sum(positions == 2)], counts(k,:)));
    ALLEEG(k).data = double(ALLEEG(k).data);
end
tf = {'cycles', 0, 'nfreqs', 8, 'freqs', [5 20], 'timesout', 10, 'trialbase', trialbase, ...
    'scale', scale, 'baseline', baseline};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {'Cz'}, 'recompute', 'on', 'ersp', 'on', 'erspparams', tf);
[~, cells, times, freqs] = std_erspplot(STUDY, ALLEEG, 'channels', {'Cz'}, 'noplot', 'on');
cells = cellfun(@double, cells, 'UniformOutput', false);
end
