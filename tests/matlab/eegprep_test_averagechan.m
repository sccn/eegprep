function [values, pcond] = eegprep_test_averagechan(filename, datatype, mode)
% Two paired conditions, with three distinct trials per subject and condition.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
for k = 1:4
    subset = pop_select(EEG, 'trial', 3*(k-1) + (1:3));
    ALLEEG(k) = pop_saveset(subset, 'filename', sprintf('set%d.set', k), 'filepath', folder);
    commands{k} = {'index', k, 'subject', sprintf('S%02d', mod(k-1, 2)+1), 'condition', char('A'+(k>2))};
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'averagechan', 'updatedat', 'off', 'commands', commands);
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'condition', 'values1', {'A' 'B'}, 'variable2', '');
labels = {'Fz' 'Pz'};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, labels, datatype, 'on', ...
    'specparams', {'specmode' 'psd' 'logtrials' 'off'});
[~, cells, ~, ~, p] = feval(['std_' datatype 'plot'], STUDY, ALLEEG, 'channels', labels, ...
    'averagechan', mode, 'condstats', 'on', 'method', 'param', 'alpha', NaN, 'noplot', 'on');
values = double(cat(3, cells{:}));
pcond = double(p{1});
end
