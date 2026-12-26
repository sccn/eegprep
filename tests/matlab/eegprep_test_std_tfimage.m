function [img, times, freqs] = eegprep_test_std_tfimage(filename, datatype, averagemode, nchan)
% Read the plotted channel image of a three-subject STUDY.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
for s = 1:3
    sub = pop_select(EEG, 'trial', (s-1)*20 + (1:20));
    ALLEEG(s) = pop_saveset(sub, 'filename', sprintf('S%d.set', s), 'filepath', folder);
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'tf', 'updatedat', 'off', 'commands', ...
    { {'index', 1, 'subject', 'S1'}, {'index', 2, 'subject', 'S2'}, {'index', 3, 'subject', 'S3'} });
labels = { ALLEEG(1).chanlocs(1:nchan).labels };
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, labels, 'ersp', 'on', 'itc', 'on', 'recompute', 'on', ...
    'erspparams', {'cycles', [3 0.8], 'nfreqs', 8, 'ntimesout', 20});
STUDY = pop_erspparams(STUDY, 'averagemode', averagemode, 'averagechan', fastif(nchan > 1, 'on', 'off'));
[~, ~, times, freqs] = feval(['std_' datatype 'plot'], STUDY, ALLEEG, 'channels', labels);
fig = gcf;
closeFigure = onCleanup(@() close(fig));
times = double(times);
freqs = double(freqs);
% The color bar can also be an image.
for handle = findall(fig, 'Type', 'image')'
    if isequal(size(handle.CData), [numel(freqs), numel(times)])
        img = double(handle.CData);
        return
    end
end
error('No %s image matched the frequency and time axes.', datatype);
end
