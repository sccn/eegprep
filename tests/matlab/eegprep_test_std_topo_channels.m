function [grids, x, y, topo, topoall, topopol, subsetpol] = eegprep_test_std_topo_channels(filename, folder)
source = pop_loadset(filename);
channels = {1:32, 1:24, 32:-1:9};
commands = cell(1, 3);
for i = 1:3
    EEG = source;
    EEG.subject = sprintf('S%d', i);
    if i > 1
        k = channels{i};
        EEG.icachansind = k;
        EEG.icawinv = source.icawinv(k, 1:numel(k));
        EEG.icaweights = pinv(EEG.icawinv);
        EEG.icasphere = eye(numel(k));
        EEG.icaact = [];
    end
    ALLEEG(i) = pop_saveset(EEG, 'filename', [EEG.subject '.set'], 'filepath', folder);
    commands{i} = {'index', i, 'subject', EEG.subject};
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'ICA channels', 'updatedat', 'off', 'commands', commands);
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, 'components', 'scalp', 'on', 'recompute', 'on');
grids = nan(3, 32, 67, 67);
for i = 1:3
    for k = 1:numel(channels{i})
        grids(i,k,:,:) = std_readtopo(ALLEEG, i, k);
    end
end
[~, y, x] = std_readtopo(ALLEEG, 2, 1);
STUDY.cluster(2).sets = repelem(1:3, 4);
STUDY.cluster(2).comps = repmat(1:4, 1, 3);
STUDY.cluster(3).sets = [2 2 2 2];
STUDY.cluster(3).comps = 1:4;
STUDY = std_readtopoclust(STUDY, ALLEEG, 2);
STUDY = std_readtopoclust(STUDY, ALLEEG, 3);
topo = STUDY.cluster(2).topo;
topoall = permute(cat(3, STUDY.cluster(2).topoall{:}), [3 1 2]);
topopol = STUDY.cluster(2).topopol;
subsetpol = STUDY.cluster(3).topopol;
end
