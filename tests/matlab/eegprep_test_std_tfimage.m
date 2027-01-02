function [images, times, freqs, cells, pcond] = eegprep_test_std_tfimage(filename, datatype, averagemode, nchan, averagechan, paired)
% Read plotted STUDY images or paired condition statistics for three subjects.
if nargin < 6, paired = false; end
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
ncond = 1 + paired;
ntrials = 20 / ncond;
conditions = {'A', 'B'};
commands = {};
for k = 1:3*ncond
    sub = pop_select(EEG, 'trial', (k-1)*ntrials + (1:ntrials));
    ALLEEG(k) = pop_saveset(sub, 'filename', sprintf('set%d.set', k), 'filepath', folder);
    commands{k} = {'index', k, 'subject', sprintf('S%d', ceil(k/ncond))};
    if paired
        commands{k} = [commands{k} {'condition', conditions{mod(k-1, 2)+1}}];
    end
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'tf', 'updatedat', 'off', 'commands', commands);
labels = { ALLEEG(1).chanlocs(1:nchan).labels };
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, labels, 'ersp', 'on', 'itc', 'on', 'recompute', 'on', ...
    'erspparams', {'cycles', [3 0.8], 'nfreqs', 8, 'ntimesout', 20});
STUDY = pop_erspparams(STUDY, 'averagemode', averagemode, 'averagechan', averagechan);
options = {};
if paired
    variable = STUDY.design(STUDY.currentdesign).variable(1);
    assert(strcmp(variable.label, 'condition') && strcmp(variable.pairing, 'on'));
    options = {'condstats', 'on', 'method', 'param', 'mcorrect', 'none', 'alpha', NaN, 'noplot', 'on'};
end
[~, cells, times, freqs, ~, pcond] = feval(['std_' datatype 'plot'], STUDY, ALLEEG, 'channels', labels, options{:});
times = double(times);
freqs = double(freqs);
images = [];
if paired
    pcond = double(pcond{1});
    return
end
fig = gcf;
closeFigure = onCleanup(@() close(fig));
% Exclude color bars and match scalp panels by electrode, independent of graphics order.
handles = findall(fig, 'Type', 'image');
handles = handles(arrayfun(@(h) isequal(size(h.CData), [numel(freqs), numel(times)]), handles));
if strcmp(averagechan, 'off') && nchan > 1
    assert(numel(handles) == nchan);
    titles = arrayfun(@(h) strtrim(h.Parent.Title.String), handles, 'UniformOutput', false);
    for k = 1:nchan
        match = find(strcmp(titles, labels{k}));
        assert(isscalar(match));
        images(:,:,k) = double(handles(match).CData);
    end
else
    assert(isscalar(handles));
    images = double(handles.CData);
end
end
