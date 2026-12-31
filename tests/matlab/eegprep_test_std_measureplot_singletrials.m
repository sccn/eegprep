function [data, probabilities, amplitudes] = eegprep_test_std_measureplot_singletrials(filename)
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_select(pop_loadset(filename), 'channel', {'Cz'});
for k = 1:2
    part = pop_select(EEG, 'trial', (1:40)+40*(k-1));
    part.subject = sprintf('S%02d', k);
    ALLEEG(k) = pop_saveset(part, 'filename', [part.subject '.set'], 'filepath', folder);
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'Position', 'updatedat', 'off', ...
    'commands', {{'index', 1, 'subject', 'S01'}, {'index', 2, 'subject', 'S02'}});
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'position', 'values1', {1 2});
for k = 1:2
    ALLEEG(k).data = double(ALLEEG(k).data);
end
tf = {'cycles', 0, 'nfreqs', 8, 'freqs', [5 20], 'timesout', 20};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {'Cz'}, 'erp', 'on', 'spec', 'on', ...
    'specparams', {'specmode', 'fft'}, 'ersp', 'on', 'erspparams', tf, 'savetrials', 'on', 'recompute', 'on');
STUDY = pop_statparams(STUDY, 'condstats', 'on', 'singletrials', 'on', 'method', 'param');
[~, trials] = std_readdata(STUDY, ALLEEG, 'channels', {'Cz'}, 'datatype', 'itc', 'singletrials', 'on');
amplitudes = cellfun(@(x) double(abs(x)), trials, 'UniformOutput', false);
plots = {@std_erpplot, @std_specplot, @std_erspplot, @std_itcplot};
options = {{}, {'subject', 'S01'}, {'subbaseline', 'on'}, {'timerange', [100 600]}};
data = {};
probabilities = {};
for k = 1:4
    for j = 1:4
        if (k == 3 && j < 3) || (k == 4 && j == 2), continue; end
        args = {'channels', {'Cz'}, 'noplot', 'on', options{k}{:}};
        if j < 3
            [~, cells, ~, ~, pc] = plots{j}(STUDY, ALLEEG, args{:});
        else
            [~, cells, ~, ~, ~, pc] = plots{j}(STUDY, ALLEEG, args{:});
        end
        data(end+1, :) = cellfun(@double, cells(:)', 'UniformOutput', false);
        probabilities{end+1} = double(pc{1});
    end
end
end
