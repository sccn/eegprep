function [maps, probabilities, channels] = eegprep_test_std_scalp_values(filename)
% Rows are ERP, spectrum, ERSP and ITC. Columns of maps are conditions A and B.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
labels = {EEG.chanlocs.labels};
channels = strjoin(labels, ',');
conditions = {'A', 'B'};
commands = cell(1, 6);
for k = 1:6
    block = pop_select(EEG, 'trial', (k-1)*13 + (1:13));
    block.subject = sprintf('S%d', ceil(k/2));
    block.condition = conditions{1 + mod(k-1, 2)};
    name = [block.subject block.condition '.set'];
    ALLEEG(k) = pop_saveset(block, 'filename', name, 'filepath', folder);
    commands{k} = {'index', k, 'subject', block.subject, 'condition', block.condition};
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'Scalp values', 'updatedat', 'off', 'commands', commands);
STUDY = std_makedesign(STUDY, ALLEEG, 1, 'variable1', 'condition', 'values1', conditions);
assert(strcmp(STUDY.design(1).variable(1).pairing, 'on'));
grid = {'cycles', 0, 'freqs', [8 30], 'nfreqs', 4, 'timesout', 5};
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, labels, 'erp', 'on', 'spec', 'on', ...
    'ersp', 'on', 'itc', 'on', 'erspparams', grid, 'recompute', 'on');
STUDY = pop_statparams(STUDY, 'condstats', 'on', 'method', 'param', 'mode', 'eeglab');
options = {'channels', labels, 'noplot', 'on'};
STUDY = pop_erpparams(STUDY, 'topotime', [101.5625 203.125]);
[~, erp, ~, ~, pERP] = std_erpplot(STUDY, ALLEEG, options{:});
STUDY = pop_specparams(STUDY, 'topofreq', [8 12]);
[~, spec, ~, ~, pSpec] = std_specplot(STUDY, ALLEEG, options{:});
STUDY = pop_erspparams(STUDY, 'topotime', [-125 500], 'topofreq', [8 20], 'subbaseline', 'off');
[~, ersp, ~, ~, ~, pERSP] = std_erspplot(STUDY, ALLEEG, options{:});
[~, itc, ~, ~, ~, pITC] = std_itcplot(STUDY, ALLEEG, options{:});
maps = [erp(:)'; spec(:)'; ersp(:)'; itc(:)'];
probabilities = {pERP{1}; pSpec{1}; pERSP{1}; pITC{1}};
end
