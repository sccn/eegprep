function [channel, parent, child, times] = eegprep_test_std_subject_order(filename, reverse)
% Compare signed ERPs in a reversed STUDY with reads of each subject.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
base = pop_select(pop_loadset(char(filename)), 'trial', 1:20, 'point', [100 164]);
subjects = {'S2', 'S1'};
scales = [3 1];
for k = 1:2
    EEG = base;
    EEG.subject = subjects{k};
    EEG.data = EEG.data .* scales(k);
    EEG.icaact = [];
    A(k) = pop_saveset(EEG, 'filename', [EEG.subject '.set'], 'filepath', folder);
end
[S, A] = std_editset([], A, 'name', 'Subject order', 'updatedat', 'off', ...
    'commands', {{'index', 1, 'subject', 'S2'}, {'index', 2, 'subject', 'S1'}});
if reverse
    S = std_makedesign(S, A, 1, 'variable1', '', 'subjselect', subjects);
    order = [2 1];
else
    S = std_makedesign(S, A, 1, 'variable1', '');
    order = [1 2];
end
[S, A] = std_precomp(S, A, {'FPz'}, 'erp', 'on', 'recompute', 'on');
[S, A] = std_precomp(S, A, 'components', 'allcomps', 'on', 'erp', 'on', ...
    'scalp', 'on', 'recompute', 'on');
assert(isequal({S.datasetinfo.subject}, {'S2', 'S1'}));
S.cluster(2).name = 'Mixed';
S.cluster(2).sets = [1 2];
S.cluster(2).comps = [2 1];
[~, ch, times] = std_readdata(S, A, 'channels', {'FPz'}, 'datatype', 'erp');
[~, par] = std_readdata(S, A, 'clusters', 1, 'datatype', 'erp', 'componentpol', 'off');
[~, sub] = std_readdata(S, A, 'clusters', 2, 'datatype', 'erp', 'componentpol', 'off');
channel = double(ch{1});
parent = double(par{1});
child = double(sub{1});
times = double(times);
for k = 1:2
    name = sprintf('S%d', order(k));
    [~, c] = std_readerp(S, A, 'channels', {'FPz'}, 'subject', name);
    [~, p] = std_readerp(S, A, 'clusters', 1, 'subject', name, 'componentpol', 'off');
    [~, pol] = std_readerp(S, A, 'clusters', 1, 'subject', name, 'componentpol', 'on');
    namedCh{k} = c{1};
    namedParent{k} = p{1};
    namedChild{k} = p{1}(:, order(k));
    namedPlot{k} = pol{1};
end
assert(isequal(channel, [namedCh{:}]));
assert(isequal(parent, [namedParent{:}]));
% EEGLAB reads one IC and the full block within one single precision step at peak amplitude.
assert(max(abs(child - double([namedChild{:}])), [], 'all') <= eps(max(abs(sub{1}(:)))));
[~, chPlot] = std_erpplot(S, A, 'channels', {'FPz'}, 'noplot', 'on');
[~, parPlot] = std_erpplot(S, A, 'clusters', 1, 'noplot', 'on');
assert(isequal(chPlot{1}, [namedCh{:}]));
assert(isequal(parPlot{1}, [namedPlot{:}]));
end
