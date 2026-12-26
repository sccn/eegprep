function [ersp, itc, times, freqs] = eegprep_test_std_precomp_singleton(filename, order, varargin)
% Read a single FPz cell after splitting off the first epoch.
if nargin < 2, order = 'forward'; end
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
label = EEG.chanlocs(1).labels;
[~, trialinfo] = std_maketrialinfo([], EEG);
epochs = {1, 2:13};
if strcmp(order, 'reverse'), epochs = fliplr(epochs); end
if strcmp(order, 'lone'), epochs = epochs(1); end
commands = cell(1, numel(epochs));
for k = 1:numel(epochs)
    part = pop_select(EEG, 'trial', epochs{k}, 'channel', {label});
    condition = sprintf('c%d', k);
    ALLEEG(k) = pop_saveset(part, 'filename', [condition '.set'], 'filepath', folder);
    commands{k} = {'index', k, 'subject', 'S01', 'session', 1, 'condition', condition};
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'singleton', 'updatedat', 'off', 'commands', commands);
for k = 1:numel(epochs)
    ALLEEG(k).xmin = EEG.xmin;
    ALLEEG(k).xmax = EEG.xmax;
    ALLEEG(k).times = EEG.times;
    STUDY.datasetinfo(k).trialinfo = trialinfo{1}(epochs{k});
    if ~isempty(varargin), ALLEEG(k).data = double(ALLEEG(k).data); end
end
if numel(epochs) == 2
    STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'condition', 'values1', {{'c1' 'c2'}});
end
tf = {'cycles', 0, 'nfreqs', 8, 'ntimesout', 20, varargin{:}};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {label}, 'ersp', 'on', 'itc', 'on', ...
    'recompute', 'on', 'savetrials', 'on', 'erspparams', tf);
[~, trials] = std_readdata(STUDY, ALLEEG, 'channels', {label}, 'datatype', 'ersp', 'singletrials', 'on');
assert(isscalar(trials) && isequal(size(trials{1}), [8 20 13]));
[~, ersp, times, freqs] = std_erspplot(STUDY, ALLEEG, 'channels', {label}, 'noplot', 'on');
[~, itc] = std_readdata(STUDY, ALLEEG, 'channels', {label}, 'datatype', 'itc');
ersp = double(ersp{1});
itc = double(itc{1});
end
