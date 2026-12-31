function [maps, times, freqs] = eegprep_test_std_erspplot_options(filename, pinned)
% Cz maps from one recording and the same subject's two recordings pooled.
if nargin < 1
    filename = fullfile(fileparts(which('eeglab')), 'sample_data', 'eeglab_data_epochs_ica.set');
end
if nargin < 2
    pinned = false;
end
options = {{}, {'trialbase', 'on'}, {'basenorm', 'on'}, {'scale', 'abs'}, ...
           {'baseline', [-500 0]}, {'baseline', NaN}, {'trialbase', 'full'}, ...
           {'basenorm', 'on', 'baseline', NaN}};
if pinned
    % 7620314bc takes the logarithm of signed z scores unless scale is explicit.
    options{3} = [options{3} {'scale', 'abs'}];
end
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
epochs = {1:17, 18:37};
commands = {};
for k = 1:2
    part = pop_select(EEG, 'trial', epochs{k}, 'channel', {'Cz'});
    sets(k) = pop_saveset(part, 'filename', sprintf('c%d.set', k), 'filepath', folder);
    commands{k} = {'index', k, 'subject', 'S01', 'session', 1, 'condition', sprintf('c%d', k)};
    [S, A] = std_editset([], sets, 'name', 'options', 'updatedat', 'off', 'commands', commands);
    if k == 2
        S = std_makedesign(S, A, 1, 'variable1', 'condition', 'values1', {{'c1' 'c2'}});
    else
        S = std_makedesign(S, A, 1, 'variable1', '');
    end
    for j = 1:k
        A(j).data = double(A(j).data);
    end
    for j = 1:numel(options)
        tf = {'cycles', 0, 'nfreqs', 8, 'freqs', [5 20], 'timesout', 20, options{j}{:}};
        [S, A] = std_precomp(S, A, {'Cz'}, 'ersp', 'on', 'recompute', 'on', 'erspparams', tf);
        [~, data, t, f] = std_erspplot(S, A, 'channels', {'Cz'}, 'noplot', 'on');
        assert(isscalar(data) && isequal(size(data{1}), [8 20]));
        if k == 1 && j == 1
            times = t;
            freqs = f;
        end
        assert(isequal(times, t) && isequal(freqs, f));
        maps(:, :, j, k) = double(data{1});
    end
end
end
