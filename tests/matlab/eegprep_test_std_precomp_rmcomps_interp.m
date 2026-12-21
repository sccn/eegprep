function [erp, spec] = eegprep_test_std_precomp_rmcomps_interp(filename, precision, varargin)
% Return samples (or frequencies) x channels x subjects from a temporary STUDY.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
labels = {EEG.chanlocs.labels};
for k = 1:2
    current = EEG;
    if k == 2 && any(strcmp(varargin(1:2:end), 'interp'))
        current = pop_select(current, 'nochannel', 1);
    end
    current.subject = sprintf('S%02d', k);
    current.reject.gcompreject = false(1, size(current.icaweights, 1));
    current.reject.gcompreject([1 3]) = true;
    ALLEEG(k) = pop_saveset(current, 'filename', [current.subject '.set'], 'filepath', folder);
end
[STUDY, ALLEEG] = std_editset([], ALLEEG, 'name', 'removal', 'updatedat', 'off', ...
    'commands', {{'index', 1, 'subject', 'S01'}, {'index', 2, 'subject', 'S02'}});
STUDY.cluster(2).sets = [1 1 2];
STUDY.cluster(2).comps = [2 5 4];
for k = 1:2
    ALLEEG(k).data = cast(ALLEEG(k).data, precision);
end
[STUDY, ALLEEG] = std_precomp(STUDY, ALLEEG, {}, 'erp', 'on', 'spec', 'on', ...
    'recompute', 'on', varargin{:});
[~, erp] = std_readdata(STUDY, ALLEEG, 'channels', labels, 'datatype', 'erp');
[~, spec] = std_readdata(STUDY, ALLEEG, 'channels', labels, 'datatype', 'spec');
erp = double(erp{1});
spec = double(spec{1});
end
