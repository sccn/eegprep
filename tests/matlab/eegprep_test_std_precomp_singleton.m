function [ersp, itc, times, freqs] = eegprep_test_std_precomp_singleton(filename, order, varargin)
% Compare the combined component cell or FPz after splitting off the first epoch.
components = ~isempty(varargin) && strcmp(varargin{1}, 'components');
if components, varargin(1) = []; end
if nargin < 2, order = 'forward'; end
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
label = EEG.chanlocs(1).labels;
[~, trialinfo] = std_maketrialinfo([], EEG);
epochs = {1, 2:13};
if strcmp(order, 'whole'), epochs = {1:13}; end
if strcmp(order, 'reverse'), epochs = fliplr(epochs); end
if strcmp(order, 'lone'), epochs = epochs(1); end
commands = cell(1, numel(epochs));
for k = 1:numel(epochs)
    if components
        part = pop_select(EEG, 'trial', epochs{k});
    else
        part = pop_select(EEG, 'trial', epochs{k}, 'channel', {label});
    end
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
    if components, ALLEEG(k).icaact = []; end
    if ~isempty(varargin), ALLEEG(k).data = double(ALLEEG(k).data); end
end
if numel(epochs) == 2
    STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'condition', 'values1', {{'c1' 'c2'}});
end
target = {label};
if components, target = 'components'; end
tf = {'cycles', 0, 'nfreqs', 8, 'ntimesout', 20, varargin{:}};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, target, 'ersp', 'on', 'itc', 'on', ...
    'recompute', 'on', 'savetrials', 'on', 'erspparams', tf);
if components
    files = dir(fullfile(folder, '*.icatimef'));
    trials = load(fullfile(folder, files(1).name), '-mat', 'comp1');
    assert(isequal(size(trials.comp1), [8 20 13]));
    [~, ersp, times, freqs] = std_erspplot(STUDY, ALLEEG, 'clusters', 1, 'noplot', 'on');
    [~, itc] = std_readdata(STUDY, ALLEEG, 'clusters', 1, 'datatype', 'itc');
    for cellData = {ersp, itc}
        values = cellData{1};
        assert(isscalar(values) && isequal(size(values{1}), [8 20 32]) && all(isfinite(values{1}(:))));
    end
else
    [~, trials] = std_readdata(STUDY, ALLEEG, 'channels', {label}, 'datatype', 'ersp', 'singletrials', 'on');
    assert(isscalar(trials) && isequal(size(trials{1}), [8 20 13]));
    [~, ersp, times, freqs] = std_erspplot(STUDY, ALLEEG, 'channels', {label}, 'noplot', 'on');
    [~, itc] = std_readdata(STUDY, ALLEEG, 'channels', {label}, 'datatype', 'itc');
end
ersp = double(ersp{1});
itc = double(itc{1});
if components && strcmp(order, 'forward')
    [e, i, t, f] = eegprep_test_std_precomp_singleton(filename, 'whole', 'components', varargin{:});
    assert(isequal(times,t) && isequal(freqs,f) && isequal(ersp,e) && isequal(itc,i));
end
end
