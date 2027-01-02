function [sp, sf, er, et, ef, it] = eegprep_test_std_comp_pooled(filename, variable, baseline, options, varargin)
% Pool two conditions from one decomposition in EEGLAB.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
epochs = {1:17, 18:37};
for k = 1:2
    part = pop_select(EEG, 'trial', epochs{k});
    ALLEEG(k) = pop_saveset(part, 'filename', sprintf('c%d.set', k), 'filepath', folder);
    commands{k} = {'index', k, 'subject', 'S01', 'session', 1, 'condition', sprintf('c%d', k)};
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'pooled', 'updatedat', 'off', 'commands', commands);
for k = 1:2
    ALLEEG(k).data = double(ALLEEG(k).data);
    ALLEEG(k).icaact = [];
end
if strcmp(variable, 'position')
    levels = {1 2};
else
    levels = {{'c1' 'c2'}};
end
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', variable, 'values1', levels);
tf = {'cycles', 0, 'nfreqs', 8, 'freqs', [5 20]};
if ~isequal(baseline, 'default')
    tf = [tf {'baseline', baseline}];
end
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, 'components', 'recompute', 'on', ...
    'scalp', 'on', 'spec', 'on', 'ersp', 'on', 'itc', 'on', 'savetrials', 'on', ...
    'specparams', varargin, 'erspparams', [tf options]);
args = {'clusters', 1, 'noplot', 'on'};
[~, sp, sf] = std_specplot(STUDY, ALLEEG, args{:});
if any(strcmp(options(1:2:end), 'trialbase'))
    % EEGLAB 7620314bc uses the trial axis for time in a multi-component baseline.
    er = cell(size(sp));
    for c = 1:numel(STUDY.cluster(1).comps)
        [~, part, et, ef] = std_erspplot(STUDY, ALLEEG, args{:}, 'comps', c);
        for k = 1:numel(part)
            er{k}(:, :, c) = part{k};
        end
    end
else
    [~, er, et, ef] = std_erspplot(STUDY, ALLEEG, args{:});
end
[~, it] = std_itcplot(STUDY, ALLEEG, args{:});
sp = cellfun(@double, sp, 'UniformOutput', false);
er = cellfun(@double, er, 'UniformOutput', false);
it = cellfun(@double, it, 'UniformOutput', false);
sf = double(sf);
et = double(et);
ef = double(ef);
end
