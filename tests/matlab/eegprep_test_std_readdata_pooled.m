function [erp, spec, ersp, itc] = eegprep_test_std_readdata_pooled(filename, factor, baseline, varargin)
% Read the pooled Cz trials of two recordings of one subject.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
epochs = {1:17, 18:37};
for k = 1:2
    part = pop_select(EEG, 'trial', epochs{k}, 'channel', {'Cz'});
    ALLEEG(k) = pop_saveset(part, 'filename', sprintf('c%d.set', k), 'filepath', folder);
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'pooled', 'updatedat', 'off', ...
    'commands', {{'index', 1, 'subject', 'S01', 'session', 1, 'condition', 'c1'}, ...
                 {'index', 2, 'subject', 'S01', 'session', 1, 'condition', 'c2'}});
if strcmp(factor, 'position')
    levels = {1 2};
else
    levels = {{'c1' 'c2'}};
end
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', factor, 'values1', levels);
for k = 1:2
    ALLEEG(k).data = double(ALLEEG(k).data);
end
tf = {'cycles', 0, 'nfreqs', 8, 'freqs', [5 20], 'timesout', 10};
if strcmp(baseline, 'off')
    tf = [tf {'baseline', NaN}];
end
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {'Cz'}, 'recompute', 'on', ...
    'erp', 'on', 'spec', 'on', 'ersp', 'on', 'itc', 'on', 'erspparams', tf, 'specparams', varargin);
[~, erp] = std_readdata(STUDY, ALLEEG, 'channels', {'Cz'}, 'datatype', 'erp');
[~, spec] = std_readdata(STUDY, ALLEEG, 'channels', {'Cz'}, 'datatype', 'spec');
if strcmp(baseline, 'off')
    [~, ersp] = std_readdata(STUDY, ALLEEG, 'channels', {'Cz'}, 'datatype', 'ersp');
    ersp = cellfun(@(p) 10*log10(double(p)), ersp, 'UniformOutput', false);
else
    [~, ersp] = std_erspplot(STUDY, ALLEEG, 'channels', {'Cz'}, 'noplot', 'on');
    ersp = cellfun(@double, ersp, 'UniformOutput', false);
end
[~, itc] = std_readdata(STUDY, ALLEEG, 'channels', {'Cz'}, 'datatype', 'itc');
erp = cellfun(@double, erp, 'UniformOutput', false);
spec = cellfun(@double, spec, 'UniformOutput', false);
itc = cellfun(@double, itc, 'UniformOutput', false);
end
