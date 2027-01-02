function [power, db, times, freqs, itc, activations] = eegprep_test_std_readdata_ersp(filename, target, baseline, trialbase, timerange)
% Compare the public reader and plot on the same temporary S01 files.
if nargin < 1, filename = fullfile(fileparts(which('eeglab')), 'sample_data', 'eeglab_data_epochs_ica.set'); end
if nargin < 2, target = 'Pz'; end
if nargin < 3, baseline = 0; end
if nargin < 4, trialbase = 'off'; end
if nargin < 5, timerange = []; end
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
EEG = pop_loadset(filename);
EEG = pop_saveset(EEG, 'filename', 'S01.set', 'filepath', folder);
[S, A] = std_editset([], EEG, 'name', 'ersp', 'updatedat', 'off', ...
    'commands', { { 'index', 1, 'subject', 'S01' } });
opts = {'cycles', 0, 'nfreqs', 10, 'ntimesout', 10, 'freqs', [4 64], 'baseline', baseline, ...
    'trialbase', trialbase};
selection = {'channels', {'Pz'}, 'timerange', timerange};
activations = [];
if strcmp(target, 'components')
    selection{1} = 'clusters';
    selection{2} = 1;
    % Use the same component input as std_ersp.m to isolate ERSP from ICA rounding.
    activations = eeg_getdatact(A, 'component', 1:size(A.icaweights, 1));
elseif strcmp(target, 'channels')
    % The pinned reader needs all channel indices in the file.
    target = {};
else
    target = {target};
end
[S, A] = std_precomp(S, A, target, 'ersp', 'on', 'itc', 'on', 'erspparams', opts, ...
    'recompute', 'on', 'interp', 'off');
[~, P, times, freqs] = std_readdata(S, A, selection{:}, 'datatype', 'ersp', 'singletrials', 'off');
[~, D, t, f] = std_erspplot(S, A, selection{:}, 'noplot', 'on');
assert(isequal(t, times) && isequal(f, freqs));
[~, I] = std_readdata(S, A, selection{:}, 'datatype', 'itc', 'singletrials', 'off');
power = double(P{1});
db = double(D{1});
itc = double(I{1});
end
